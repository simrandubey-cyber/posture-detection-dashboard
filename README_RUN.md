# Running the corrected project

The ZIP contained only the `prediction/` package. Copy the corrected files
into your existing project so that the layout stays:

```
Dashboard_project/            <- your project root (run everything from here)
├── models/                   <- your existing files, unchanged
│   ├── best.pt
│   ├── posture_model_package.joblib
│   ├── front_posture_logistic_regression.joblib
│   └── pose_landmarker_full.task
├── prediction/               <- replace with Posture_Detection_FIXED/prediction
│   ├── camera_stream.py      (new)
│   ├── live_webrtc.py        (fixed)
│   ├── side_live.py          (fixed)
│   ├── side_prediction.py    (fixed: overlay returns frame)
│   └── front_live.py, front_prediction.py, live_webrtc_backup.py (unchanged)
└── tests/                    <- copy Posture_Detection_FIXED/tests
```

Your original files are in `backup_original/prediction/`.

## Run (Windows, from the project root)

Streamlit dashboard (unchanged usage, uses `live_webrtc.SideCameraProcessor`):

```bash
streamlit run <your_app>.py
```

Watch the terminal for one line every 10 s:
`SIDE STATUS: camera 30.0 fps | YOLO 12.9 fps (70 ms) | predictions 57 | ...`

Stand-alone OpenCV scripts:

```bash
python -m prediction.side_live
```

```bash
python -m prediction.front_live
```

## Hardware verification on your PC (recommended order)

1. Side camera only, no models, 5 minutes:

```bash
python tests/test_side_camera_capture.py --seconds 300
```

```bash
python tests/test_side_camera_capture.py --raw --seconds 300
```

2. Side camera + YOLO11:

```bash
python tests/test_side_yolo.py --seconds 300
```

3. Full side pipeline exactly as streamlit-webrtc runs it, 10 minutes:

```bash
python tests/test_webrtc_pipeline.py --seconds 600
```

4. Both cameras simultaneously, 10 minutes:

```bash
python tests/test_webrtc_pipeline.py --both --seconds 600
```

5. No-camera regression tests:

```bash
python tests/test_regression_no_camera.py
```

Each test prints `PASS` or `FAIL` at the end. Press `q` in a video window to stop early.
Add `--no-display` to run without windows.
