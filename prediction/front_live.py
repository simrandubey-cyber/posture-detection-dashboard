
from collections import deque
from pathlib import Path
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from prediction.front_prediction import (
    MODEL_PATH,
    LANDMARKER_PATH,
    _extract_frame_measurements,
    _draw_front_overlay,
    _make_feature_row,
    FEATURE_COLUMNS,
)


# ---------------- SETTINGS ----------------

CAMERA_INDEX = 1
WINDOW_SECONDS = 5
PREDICTION_INTERVAL = 1

# -------------------------------------------


def run_front_live():

    # Check required files
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not LANDMARKER_PATH.is_file():
        raise FileNotFoundError(
            f"MediaPipe model not found: {LANDMARKER_PATH}"
        )

    print("Loading front posture model...")

    model = joblib.load(MODEL_PATH)

    # Check feature order
    model_features = getattr(model, "feature_names_in_", None)

    if model_features is not None:
        if list(model_features) != FEATURE_COLUMNS:
            raise ValueError("Model feature order does not match.")

    print("Model loaded successfully.")

    # Open built-in front camera
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera {CAMERA_INDEX}."
        )

    print("Front camera connected.")
    print("Press Q to stop live detection.")

    # Create MediaPipe PoseLandmarker
    base_options = python.BaseOptions(
        model_asset_path=str(LANDMARKER_PATH)
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    landmarker = vision.PoseLandmarker.create_from_options(options)

    # Store detected measurements from the recent 5 seconds
    frame_records = deque()

    start_time = time.perf_counter()
    previous_timestamp_ms = -1
    frame_number = 0
    last_prediction_time = 0

    current_prediction = None
    current_probabilities = None
    status = "Collecting pose data..."

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            height, width = frame.shape[:2]

            # Calculate elapsed time
            elapsed = time.perf_counter() - start_time

            # MediaPipe VIDEO mode requires increasing timestamps
            timestamp_ms = int(elapsed * 1000)
            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp_ms + 1
            )
            previous_timestamp_ms = timestamp_ms

            # Convert BGR to RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb)
            )

            # Detect body landmarks
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            landmarks = None
            measurements = None

            if result.pose_landmarks:

                landmarks = result.pose_landmarks[0]

                measurements = _extract_frame_measurements(
                    landmarks,
                    width,
                    height
                )

                # Save measurements for the rolling window
                frame_records.append({
                    "frame_number": frame_number,
                    "timestamp_seconds": elapsed,
                    **measurements
                })

            # Keep only measurements from the latest 5 seconds
            while (
                frame_records
                and frame_records[0]["timestamp_seconds"]
                < elapsed - WINDOW_SECONDS
            ):
                frame_records.popleft()

            # Draw the existing front-view landmarks
            display_frame = _draw_front_overlay(
                frame,
                landmarks,
                measurements
            )

            # Wait until the first 5-second window is collected
            if elapsed < WINDOW_SECONDS:
                status = (
                    f"Collecting data: "
                    f"{min(elapsed / WINDOW_SECONDS * 100, 100):.0f}%"
                )

            # Predict every 1 second after the first window
            elif (
                elapsed - last_prediction_time
                >= PREDICTION_INTERVAL
            ):

                last_prediction_time = elapsed

                try:

                    feature_frame, valid_intervals = (
                        _make_feature_row(list(frame_records))
                    )

                    prediction = str(
                        model.predict(feature_frame)[0]
                    ).lower()

                    probabilities = model.predict_proba(
                        feature_frame
                    )[0]

                    current_probabilities = {
                        str(class_name).lower(): float(probability)
                        for class_name, probability
                        in zip(model.classes_, probabilities)
                    }

                    current_prediction = prediction

                    status = "Prediction updated"

                except ValueError:
                    status = "Waiting for enough valid pose data..."

            # Display prediction
            if current_prediction is not None:

                label = current_prediction.upper()

                color = (
                    (60, 80, 230)
                    if current_prediction == "bad"
                    else (70, 180, 70)
                )

                bad_prob = current_probabilities.get("bad", 0)
                good_prob = current_probabilities.get("good", 0)

                cv2.putText(
                    display_frame,
                    f"POSTURE: {label}",
                    (20, height - 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    display_frame,
                    f"Good: {good_prob * 100:.1f}%",
                    (20, height - 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    display_frame,
                    f"Bad: {bad_prob * 100:.1f}%",
                    (20, height - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    display_frame,
                    status,
                    (20, height - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

            cv2.imshow(
                "Front Camera - Live Posture Detection",
                display_frame
            )

            frame_number += 1

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()

        print("Front live detection stopped.")


if __name__ == "__main__":
    run_front_live()
