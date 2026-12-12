# Side-camera freeze: root cause, fix and verification

## 1. Root cause

`prediction/live_webrtc.py`, `SideCameraProcessor.recv()`, original line 494:

```python
if np.any(safe_keypoints[:, 2] >= side.POINT_DRAW_THRESHOLD):
    image = side._draw_spine_overlay(image, safe_keypoints)   # <-- BUG
```

`side_prediction._draw_spine_overlay()` draws on the frame **in place and
returns nothing (`None`)**. Assigning its return value replaced the camera
image with `None`. The next lines (`cv2.rectangle`, `cv2.putText`,
`av.VideoFrame.from_ndarray(image)`) then raise
`AttributeError: 'NoneType' object has no attribute 'dtype'`.

How streamlit-webrtc handles that (checked in its source code,
`streamlit_webrtc/process.py`): on the first exception from
`processor.recv()`, the processing worker thread logs
`Error occurred in the WebRTC thread` and **exits for good**. The track
then re-raises that exception on every later frame, so no new processed
frame is ever produced, and the browser `<video>` element keeps showing
the last good frame. This explains every symptom you saw:

| Symptom | Explanation |
|---|---|
| Video freezes on the last frame | The webrtc track stopped producing frames |
| YOLO / keypoints / Random Forest stop | `recv()` no longer runs, so no frames reach the worker queue; the worker waits forever on `queue.get()` |
| Front camera keeps working | `FrontCameraProcessor` is a separate track with its own worker; `_draw_front_overlay()` *does* return a frame |
| Camera "opens fine" | Capture was never the problem; the crash happens in post-processing |
| Nothing useful in the terminal | Only streamlit-webrtc's logger reports it, and it is easy to miss among Streamlit logs |

The earlier `live_webrtc_backup.py` did not freeze for the same reason:
it called `_draw_spine_overlay()` inside the worker's `try/except`, so the
error was swallowed. That version did show "Side processing error", and no spine line.

## 2. Why "about 5 seconds"

The crash happens on the **first `recv()` after the worker publishes a
keypoint with confidence ≥ 0.25** (`POINT_DRAW_THRESHOLD`). Until then
`latest_keypoints` is all-NaN, the drawing branch is skipped, and the video
looks perfect. The delay before the first published detection is:

* the first YOLO `predict()` call (PyTorch start-up, model fuse and warm-up:
  1.3 s for YOLO11n on the 4-core test machine, more for larger
  weights or slower CPUs)
* plus the time until the person is in view and YOLO is confident.

On a normal laptop CPU that adds up to a few seconds, which matches the 5 seconds you
observed. That it also equals `WINDOW_SECONDS = 5` is a coincidence: the side
processor in `live_webrtc.py` has no 5-second gate.

Reproduction (streamlit-webrtc's real `AsyncVideoProcessTrack`, synthetic
30 FPS source, spine keypoints injected from 2 s on; the same check is
`tests/test_webrtc_pipeline.py --side-source synthetic --spine-stub`):

```
ORIGINAL CODE
[  5.1s] out_fps= 30.2
streamlit_webrtc.process: Error occurred in the WebRTC thread: 'NoneType' object has no attribute 'dtype'
  File ".../prediction/live_webrtc.py", line 539, in recv
AttributeError: 'NoneType' object has no attribute 'dtype'
[  5.5s] track.recv raised -> stream dead
```

## 3. Other problems found (not the freeze, but fixed because they can stop processing)

| File | Problem | Effect |
|---|---|---|
| `live_webrtc.py` | `recv()` had no exception guard | Any future overlay error would freeze the stream the same way |
| `live_webrtc.py` | Worker caught exceptions but printed nothing (`last_error` only drew "check terminal", and the terminal was empty) | Errors were invisible |
| `live_webrtc.py` | Worker thread had no stop signal; `on_ended()` not implemented | Each restart of the stream left an old YOLO thread running (CPU contention) |
| `live_webrtc.py` | No liveness check on the worker | If it ever died, the overlay would silently stop updating |
| `side_live.py` | `camera.read()` and YOLO in one loop; one failed `read()` → `break` | A single USB hiccup ended the program; slow YOLO caused stale DirectShow frames |
| `side_live.py` | `classifier.predict()` not guarded | A classifier error (e.g. NaN features with a model that does not accept NaN) would crash the loop exactly when the first 5-second window completes |

## 4. Changes (originals backed up in `backup_original/prediction/`)

| File | Change |
|---|---|
| `prediction/side_prediction.py` | `_draw_spine_overlay()` now ends with `return frame` (still draws in place). Fixes every caller that uses the return value, including `live_webrtc_backup.py`. **No change to features, thresholds or classification.** |
| `prediction/live_webrtc.py` | `SideCameraProcessor` only: overlay drawn in place (no assignment); `recv()` wrapped so it **always** returns the live frame; worker logs full tracebacks, is restarted if dead, stops on `on_ended()`; status line every 10 s (camera FPS, YOLO FPS, inference ms, predictions, dropped frames); `get_status()` for diagnostics. Same YOLO settings, same 5 s window, same 70 % coverage rule, same Random Forest code. `FrontCameraProcessor` is **byte-for-byte unchanged**. |
| `prediction/side_live.py` | Uses new `CameraStream` (one capture thread owns `VideoCapture`, keeps only the newest frame, reconnects after repeated failures or a 3 s stall); YOLO runs on the newest frame in the main thread, which also owns the GUI (`imshow`/`waitKey`); classifier wrapped in `try/except`; FPS/inference overlay and status log. Camera index 1 + DirectShow kept. Capture requests 640×480 @ 30 FPS MJPG (set `CAMERA_USE_MJPG = False` to disable). |
| `prediction/camera_stream.py` | **New.** Thread-safe camera reader used by `side_live.py` and the tests. |
| `prediction/front_live.py`, `front_prediction.py`, `live_webrtc_backup.py` | **Unchanged.** |

## 5. Tests (in `tests/`, run from the project root)

| Script | Purpose |
|---|---|
| `test_side_camera_capture.py` | Step 3: camera index 1 only, live window, status + FPS every second, default 5 min. `--raw` uses a plain `cap.read()` loop to test the driver itself |
| `test_side_yolo.py` | Step 4: capture thread + YOLO11 on newest frame; camera FPS, YOLO FPS, inference median/max |
| `test_webrtc_pipeline.py` | Step 5: full pipeline through streamlit-webrtc's own `AsyncVideoProcessTrack`; `--both` runs front (0) and side (1) together; fails on freeze, dead track, dead worker or stalled predictions |
| `test_regression_no_camera.py` | No hardware: overlay returns frame, `recv()` with detected keypoints, `recv()` never raises, worker survives a YOLO exception, camera reconnect, `side_live` end-to-end on a video file |

## 6. Test results

**Environment:** cloud Linux container, 4 CPU cores, no GPU, **no physical
cameras**, Python 3.13, ultralytics 8.4, torch 2.x CPU, streamlit-webrtc
0.79.1, mediapipe 1.3. Your model files were not in the ZIP, so the tests
used **stand-in models with the same formats**: YOLO11n-pose architecture with
`kpt_shape [4,3]` and untrained weights (realistic inference cost; for
keypoints, `--spine-stub` injects a plausible spine after the real
inference), an RF package `{"model", "feature_columns"}` with your 9 feature
columns, a 7-feature front Logistic Regression pipeline, and the official
`pose_landmarker_full.task`.

All numbers below were measured in this container. The camera sources were **synthetic frames, a
looping video file, or a still photo**, not real cameras.

| Test | Original code | Fixed code |
|---|---|---|
| `test_regression_no_camera.py` | **6/6 FAIL** (incl. `'NoneType' object has no attribute 'dtype'` in `recv`) | **6/6 PASS** |
| `test_webrtc_pipeline.py --side-source synthetic --spine-stub` (60 s) | **FAIL: track died** (`AttributeError ... 'dtype'`) at about 5.5 s | PASS |
| `test_webrtc_pipeline.py --both`, **10 min**, front = photo of people (MediaPipe + LR), side = synthetic (YOLO + keypoints + RF + spine) | n/a | **PASS**: side 17,994 frames / 600 s (**30.0 FPS output**), front 17,993 frames (**30.0 FPS**), never frozen; side YOLO 9,124 inferences (**~15 FPS**, 50-80 ms), **579 RF predictions (~1/s)**, 0 recv errors, worker alive, 0 restarts; front prediction kept updating |
| `side_live.py` **10 min** (headless, video-file source through `CameraStream`, spine stub) | n/a | **PASS**: 11,417 frames processed (camera **29.7 FPS**, processed **18-20 FPS**, YOLO 46-71 ms), **581 RF predictions**, 0 reconnects, never stopped |
| `test_side_camera_capture.py` 5 min (looping video file) | n/a | **PASS**: 8,941 frames, **29.8 FPS**, longest gap 0.05 s |
| `test_side_yolo.py` 60 s (synthetic) | n/a | camera 29.8 FPS, YOLO **20.4 FPS**, inference median 46 ms, p95 62 ms, first-call warm-up 1.1 s |

The "failed reads" counted in the file-based runs are end-of-file events
of the looping test clip (one every 10 s), not errors.

FPS figures are for YOLO11n with stand-in weights on 4 CPU cores. Your
`best.pt` and CPU will give different inference times.

## 7. What could not be verified here (hardware-dependent)

* **No physical camera was available.** Nothing here proves the Logitech
  C270 or EasyCamera behave correctly on your PC. Run the tests in
  section 8 on your machine.
* **Real weights:** your `best.pt` may be larger than YOLO11n. If inference
  is slower, the side overlay updates at YOLO speed, but the video stays
  live because frames are dropped, never queued. Check the `SIDE STATUS`
  line.
* **Streamlit page:** the app file that calls `webrtc_streamer(...)` was
  not in the ZIP. The fix works for both `async_processing=True` (default)
  and `False`, because `recv()` can no longer raise. In the browser, which
  physical camera feeds which stream is chosen by the browser's device
  picker, not by index 0/1.
* **USB bandwidth:** if `test_side_camera_capture.py --raw` itself stalls
  while the front camera is open, the cause is USB/driver bandwidth. Keep
  MJPG enabled, use a different USB port/controller, or lower the
  resolution. `CameraStream` will reconnect, but it cannot add bandwidth.
* **CPU contention:** YOLO (PyTorch) and MediaPipe share the CPU. On a slow
  laptop, consider `torch.set_num_threads(2)` or a smaller `imgsz`. These
  settings were not changed, because they affect accuracy/timing and you asked
  me not to change the model setup.
* **Classification behaviour not changed:** the webrtc side processor
  starts predicting before a full 5-second window exists, while
  `side_live.py` waits for it. I kept both as they were. Say if you
  want them aligned.
