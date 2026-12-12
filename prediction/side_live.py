
import cv2
import time
import traceback
import numpy as np
import pandas as pd

from collections import deque

from prediction.camera_stream import CameraStream, default_backend

from prediction.side_prediction import (
    _load_models,
    _extract_frame_features,
    _empty_frame_features,
    _draw_spine_overlay,
    FEATURE_COLUMNS,
    FEATURE_BASE_NAMES,
    YOLO_CONFIDENCE,
    YOLO_IMAGE_SIZE,
    MIN_FEATURE_COVERAGE_PERCENT,
)


# Camera and prediction settings
CAMERA_INDEX = 0
WINDOW_SECONDS = 5
PREDICTION_INTERVAL = 1

# Logitech C270 capture settings (MJPG keeps USB bandwidth low when the
# front camera is running at the same time). Set CAMERA_USE_MJPG = False
# to fall back to the driver's default pixel format.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_USE_MJPG = True

STATUS_LOG_SECONDS = 10


def main(camera_source=CAMERA_INDEX, max_seconds=None):

    print("Loading side-view models...")

    yolo_model, classifier = _load_models()

    print("Models loaded successfully.")

    # FIX: a dedicated thread owns the VideoCapture and always keeps the
    # newest frame; YOLO below never blocks frame acquisition, failed
    # reads no longer end the program, and a stalled camera is reopened.
    camera = CameraStream(
        camera_source,
        backend=default_backend(),
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        fps=CAMERA_FPS,
        use_mjpg=CAMERA_USE_MJPG,
        name="side camera",
    )

    try:
        camera.start()
    except RuntimeError as error:
        raise RuntimeError(
            f"Could not open the external side camera ({camera_source!r}): "
            f"{error}"
        ) from error

    print("Side camera connected.")
    print("Press Q to stop live detection.")

    frame_history = deque()

    last_prediction_time = 0
    current_prediction = None
    current_probabilities = {}
    last_error = ""

    start_time = time.perf_counter()

    last_frame_id = 0
    processed_frames = 0
    prediction_count = 0
    inference_ms = 0.0
    display_fps = 0.0
    last_status_time = time.perf_counter()
    last_status_frames = 0
    last_status_reads = 0

    window_name = "Side Camera - Live Posture Detection"

    try:

        while True:

            if max_seconds is not None and (
                time.perf_counter() - start_time >= max_seconds
            ):
                break

            frame_id, latest_frame, _ = camera.latest()

            if frame_id == last_frame_id:
                # No new frame yet: keep the window responsive.
                stale = camera.seconds_since_last_frame() or 0
                if stale > 2:
                    print(
                        f"Side camera: no new frame for {stale:.1f}s "
                        "(waiting for reconnect)",
                        flush=True
                    )
                    time.sleep(0.5)
                if cv2.waitKey(5) & 0xFF == ord("q"):
                    break
                continue

            last_frame_id = frame_id

            # Copy: the capture thread owns latest_frame.
            frame = latest_frame.copy()

            height, width = frame.shape[:2]
            current_time = time.perf_counter()

            # Run YOLO spine detection
            inference_start = time.perf_counter()

            result = yolo_model.predict(
                source=frame,
                imgsz=YOLO_IMAGE_SIZE,
                conf=YOLO_CONFIDENCE,
                verbose=False
            )[0]

            inference_ms = (time.perf_counter() - inference_start) * 1000
            processed_frames += 1

            keypoints = np.full((4, 3), np.nan)

            if (
                result.keypoints is not None
                and len(result.keypoints.data) > 0
            ):
                detected = (
                    result.keypoints.data[0]
                    .cpu()
                    .numpy()
                )

                if detected.shape == (4, 3):
                    keypoints = detected

            # Extract the same features used during training
            if np.isfinite(keypoints).all():

                frame_features = _extract_frame_features(
                    keypoints,
                    width,
                    height
                )

                _draw_spine_overlay(frame, keypoints)

            else:

                frame_features = _empty_frame_features()

                cv2.putText(
                    frame,
                    "SPINE KEYPOINTS NOT DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # Store this frame's features
            frame_history.append(
                (current_time, frame_features)
            )

            # Keep only the latest five seconds
            while (
                frame_history
                and current_time - frame_history[0][0]
                > WINDOW_SECONDS
            ):
                frame_history.popleft()

            elapsed = current_time - start_time

            # Wait for a complete window before predicting
            if (
                elapsed >= WINDOW_SECONDS
                and current_time - last_prediction_time
                >= PREDICTION_INTERVAL
            ):

                last_prediction_time = current_time

                frame_df = pd.DataFrame(
                    [row for _, row in frame_history]
                )

                feature_values = {}
                feature_coverage = {}

                total_frames = len(frame_df)

                for base_name in FEATURE_BASE_NAMES:

                    values = frame_df[base_name].dropna()

                    coverage = (
                        len(values) / total_frames * 100
                        if total_frames else 0
                    )

                    feature_coverage[base_name] = coverage

                    if (
                        coverage
                        >= MIN_FEATURE_COVERAGE_PERCENT
                    ):
                        feature_values[
                            f"{base_name}_mean"
                        ] = float(values.mean())

                    else:
                        feature_values[
                            f"{base_name}_mean"
                        ] = np.nan

                input_row = pd.DataFrame(
                    [[
                        feature_values[column]
                        for column in FEATURE_COLUMNS
                    ]],
                    columns=FEATURE_COLUMNS
                )

                if input_row.isna().all(axis=1).iloc[0]:

                    current_prediction = None
                    current_probabilities = {}
                    last_error = "Insufficient spine features"

                else:

                    # FIX: a classifier error (e.g. NaN features that the
                    # saved model does not accept) used to raise out of
                    # the loop right after the first 5-second window.
                    try:

                        current_prediction = str(
                            classifier.predict(input_row)[0]
                        ).lower()

                        probabilities = classifier.predict_proba(
                            input_row
                        )[0]

                        class_names = [
                            str(name).lower()
                            for name in classifier.classes_
                        ]

                        current_probabilities = {
                            name: float(probability)
                            for name, probability in zip(
                                class_names,
                                probabilities
                            )
                        }

                        last_error = ""
                        prediction_count += 1

                    except Exception as error:

                        current_prediction = None
                        current_probabilities = {}
                        last_error = "Prediction error - check terminal"
                        print(
                            f"Side prediction error: {error}",
                            flush=True
                        )
                        traceback.print_exc()

            # Display prediction
            if current_prediction is not None:

                label = current_prediction.upper()

                color = (
                    (0, 180, 0)
                    if current_prediction == "good"
                    else (0, 0, 255)
                )

                cv2.putText(
                    frame,
                    f"POSTURE: {label}",
                    (20, height - 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    color,
                    3
                )

                good_prob = current_probabilities.get(
                    "good", 0
                ) * 100

                bad_prob = current_probabilities.get(
                    "bad", 0
                ) * 100

                cv2.putText(
                    frame,
                    f"Good: {good_prob:.1f}%",
                    (20, height - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Bad: {bad_prob:.1f}%",
                    (200, height - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            elif last_error:

                cv2.putText(
                    frame,
                    last_error,
                    (20, height - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            else:

                remaining = max(
                    0,
                    WINDOW_SECONDS - elapsed
                )

                cv2.putText(
                    frame,
                    f"Collecting frames: {remaining:.1f}s",
                    (20, height - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            cv2.putText(
                frame,
                f"FPS: {display_fps:.1f}  YOLO: {inference_ms:.0f} ms",
                (width - 260, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            now = time.perf_counter()
            if now - last_status_time >= STATUS_LOG_SECONDS:
                span = now - last_status_time
                display_fps = (processed_frames - last_status_frames) / span
                camera_fps = (camera.read_ok - last_status_reads) / span
                print(
                    f"SIDE STATUS t={now - start_time:6.0f}s | "
                    f"camera {camera_fps:.1f} fps | "
                    f"processed {display_fps:.1f} fps | "
                    f"YOLO {inference_ms:.0f} ms | "
                    f"predictions {prediction_count} | "
                    f"last={current_prediction} | "
                    f"failed reads {camera.read_failed} | "
                    f"reconnects {camera.reconnects}",
                    flush=True
                )
                last_status_time = now
                last_status_frames = processed_frames
                last_status_reads = camera.read_ok

            cv2.imshow(
                window_name,
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.stop()
        cv2.destroyAllWindows()

        print(
            f"Side camera stopped. Processed {processed_frames} frames, "
            f"{prediction_count} predictions."
        )

    return {
        "processed_frames": processed_frames,
        "predictions": prediction_count,
        "failed_reads": camera.read_failed,
        "reconnects": camera.reconnects,
    }


if __name__ == "__main__":
    main()
