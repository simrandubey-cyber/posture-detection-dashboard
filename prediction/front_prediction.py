"""
Front-view posture prediction module.

Uses the same five geometric measurements and two time-aware angular
features as frontmodel.ipynb, then applies the saved seven-feature
StandardScaler + LogisticRegression pipeline.

Usage:
    from front_prediction import predict_front_video
    result = predict_front_video("path/to/input.mp4")

The result dictionary includes:
    prediction, probabilities, features, detection_rate,
    valid_temporal_interval_count, output_video
"""

from pathlib import Path
import tempfile

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "front_posture_logistic_regression.joblib"
LANDMARKER_PATH = PROJECT_ROOT / "models" / "pose_landmarker_full.task"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "annotated_videos"

FEATURE_COLUMNS = [
    "shoulder_tilt_abs_deg_mean",
    "head_tilt_abs_deg_mean",
    "head_offset_abs_norm_mean",
    "shoulder_width_norm_mean",
    "shoulder_height_difference_abs_norm_mean",
    "shoulder_tilt_deg_corrected_change_per_second_abs_mean",
    "head_tilt_deg_corrected_change_per_second_abs_mean",
]

# MediaPipe Pose landmark indices used by the training notebook.
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12


def _wrap_angle_180(angle):
    """Wrap an angle to the range [-90, 90), as in the training notebook."""
    return ((angle + 90) % 180) - 90


def _extract_frame_measurements(landmarks, width, height):
    """Reproduce the front notebook's five geometric measurements."""
    nose = landmarks[NOSE]
    left_ear = landmarks[LEFT_EAR]
    right_ear = landmarks[RIGHT_EAR]
    left_shoulder = landmarks[LEFT_SHOULDER]
    right_shoulder = landmarks[RIGHT_SHOULDER]

    lx, ly = left_shoulder.x * width, left_shoulder.y * height
    rx, ry = right_shoulder.x * width, right_shoulder.y * height
    lex, ley = left_ear.x * width, left_ear.y * height
    rex, rey = right_ear.x * width, right_ear.y * height

    shoulder_angle = np.degrees(np.arctan2(ry - ly, rx - lx))
    shoulder_angle = _wrap_angle_180(shoulder_angle)

    shoulder_width = np.sqrt((rx - lx) ** 2 + (ry - ly) ** 2) / height

    head_center_x = (lex + rex) / 2
    shoulder_center_x = (lx + rx) / 2
    head_offset = (head_center_x - shoulder_center_x) / height

    head_angle = np.degrees(np.arctan2(rey - ley, rex - lex))
    head_angle = _wrap_angle_180(head_angle)

    shoulder_height_difference = (ry - ly) / height

    return {
        "shoulder_tilt_deg": float(shoulder_angle),
        "shoulder_width_norm": float(shoulder_width),
        "head_offset_norm": float(head_offset),
        "head_tilt_deg": float(head_angle),
        "shoulder_height_difference_norm": float(shoulder_height_difference),
        "nose_visibility": float(nose.visibility),
        "left_ear_visibility": float(left_ear.visibility),
        "right_ear_visibility": float(right_ear.visibility),
        "left_shoulder_visibility": float(left_shoulder.visibility),
        "right_shoulder_visibility": float(right_shoulder.visibility),
    }


def _draw_front_overlay(frame_bgr, landmarks, measurements=None):
    """Draw the five selected landmarks and their simple front-view guides."""
    output = frame_bgr.copy()
    height, width = output.shape[:2]

    if landmarks is not None:
        selected = {
            "Nose": landmarks[NOSE],
            "L ear": landmarks[LEFT_EAR],
            "R ear": landmarks[RIGHT_EAR],
            "L shoulder": landmarks[LEFT_SHOULDER],
            "R shoulder": landmarks[RIGHT_SHOULDER],
        }

        points = {
            name: (int(lm.x * width), int(lm.y * height))
            for name, lm in selected.items()
        }

        # Lines: ear-to-ear, shoulder-to-shoulder, and head/shoulder centres.
        cv2.line(output, points["L ear"], points["R ear"], (255, 190, 0), 3)
        cv2.line(
            output,
            points["L shoulder"],
            points["R shoulder"],
            (0, 220, 255),
            3,
        )

        head_center = (
            int((points["L ear"][0] + points["R ear"][0]) / 2),
            int((points["L ear"][1] + points["R ear"][1]) / 2),
        )
        shoulder_center = (
            int((points["L shoulder"][0] + points["R shoulder"][0]) / 2),
            int((points["L shoulder"][1] + points["R shoulder"][1]) / 2),
        )
        cv2.line(output, points["Nose"], head_center, (255, 255, 0), 2)
        cv2.line(output, head_center, shoulder_center, (180, 80, 255), 2)

        for name, (x, y) in points.items():
            cv2.circle(output, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                output,
                name,
                (x + 7, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    # Compact per-frame measurement overlay.
    if measurements is not None:
        lines = [
            f"Shoulder tilt: {measurements['shoulder_tilt_deg']:.1f} deg",
            f"Head tilt: {measurements['head_tilt_deg']:.1f} deg",
            f"Head offset: {measurements['head_offset_norm']:.3f}",
        ]
        y = 28
        for line in lines:
            cv2.putText(
                output, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 2, cv2.LINE_AA
            )
            y += 27

    return output


def _make_feature_row(frame_records):
    """Aggregate frame and temporal features exactly as in frontmodel.ipynb."""
    detected = pd.DataFrame(frame_records)

    if detected.empty:
        raise ValueError(
            "MediaPipe did not detect a pose in any frame. "
            "Check camera angle, lighting, and whether the full upper body is visible."
        )

    # Geometric feature means from detected frames.
    feature_row = {
        "shoulder_tilt_abs_deg_mean":
            detected["shoulder_tilt_deg"].abs().mean(),

        "head_tilt_abs_deg_mean":
            detected["head_tilt_deg"].abs().mean(),

        "head_offset_abs_norm_mean":
            detected["head_offset_norm"].abs().mean(),

        "shoulder_width_norm_mean":
            detected["shoulder_width_norm"].mean(),

        "shoulder_height_difference_abs_norm_mean":
            detected["shoulder_height_difference_norm"].abs().mean(),
    }

    # Temporal features: compare consecutive detected rows.
    # Divide angular changes by the actual time difference.
    detected = detected.sort_values("frame_number").copy()

    time_difference = detected["timestamp_seconds"].diff()

    valid_intervals = time_difference > 0

    temporal_specs = [
        ("shoulder_tilt_deg", "shoulder_tilt_deg_corrected"),
        ("head_tilt_deg", "head_tilt_deg_corrected"),
    ]

    for source_feature, output_prefix in temporal_specs:
        difference = detected[source_feature].diff()

        # Correct angular wraparound.
        difference = ((difference + 90) % 180) - 90

        rate = difference.abs() / time_difference
        rate = rate[valid_intervals].dropna()

        feature_row[
            f"{output_prefix}_change_per_second_abs_mean"
        ] = float(rate.mean()) if len(rate) else np.nan

    valid_count = int(valid_intervals.sum())

    if valid_count == 0:
        raise ValueError(
            "No valid temporal intervals were available. "
            "The video needs at least two detected frames with increasing timestamps."
        )

    feature_frame = pd.DataFrame(
        [feature_row],
        columns=FEATURE_COLUMNS
    )

    if feature_frame.isna().any().any():
        missing = feature_frame.columns[
            feature_frame.isna().any()
        ].tolist()

        raise ValueError(
            "Could not calculate all required training features: "
            + ", ".join(missing)
        )

    return feature_frame, valid_count

def _write_result_panel(frame_bgr, prediction, bad_probability, good_probability):
    """Append a right-side results panel to one annotated frame."""
    height, width = frame_bgr.shape[:2]
    panel_width = 360
    panel = np.full((height, panel_width, 3), 28, dtype=np.uint8)

    label = "BAD POSTURE" if prediction == "bad" else "GOOD POSTURE"
    label_color = (60, 80, 230) if prediction == "bad" else (70, 180, 70)

    cv2.putText(panel, "FRONT VIEW ANALYSIS", (22, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "PREDICTION", (22, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 190, 190), 2, cv2.LINE_AA)
    cv2.putText(panel, label, (22, 158),
                cv2.FONT_HERSHEY_SIMPLEX, 0.82, label_color, 2, cv2.LINE_AA)

    cv2.putText(panel, f"Good: {good_probability * 100:.1f}%", (22, 225),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(panel, f"Bad:  {bad_probability * 100:.1f}%", (22, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)

    cv2.putText(panel, "Landmarks: nose, ears, shoulders", (22, 345),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(panel, "Features: 7 (training configuration)", (22, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 190, 190), 1, cv2.LINE_AA)

    return np.hstack([frame_bgr, panel])


def predict_front_video(video_path, output_dir=None):
    """
    Process one front-view video, save an annotated MP4, and predict posture.

    Args:
        video_path: path to an uploaded front-view video.
        output_dir: optional output folder. Defaults to Dashboard_project/reports/annotated_videos.

    Returns:
        Dictionary with prediction, class probabilities, feature values,
        detection statistics, and annotated video path.
    """
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Front model not found: {MODEL_PATH}")
    if not LANDMARKER_PATH.is_file():
        raise FileNotFoundError(f"MediaPipe task model not found: {LANDMARKER_PATH}")

    output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_path.stem}_front_annotated.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("The video has invalid frame dimensions.")

    base_options = python.BaseOptions(model_asset_path=str(LANDMARKER_PATH))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frame_records = []
    frame_number = 0
    detected_count = 0
    previous_timestamp_ms = -1

    # Temporary annotated video is written first; final prediction is known
    # only after all frames have been processed.
    temp_path = output_dir / f"{video_path.stem}_front_temp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    temp_writer = cv2.VideoWriter(str(temp_path), fourcc, fps, (width, height))
    if not temp_writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create temporary annotated video.")

    landmarker = vision.PoseLandmarker.create_from_options(options)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            timestamp_seconds = frame_number / fps
            timestamp_ms = int(timestamp_seconds * 1000)
            timestamp_ms = max(timestamp_ms, previous_timestamp_ms + 1)
            previous_timestamp_ms = timestamp_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            landmarks = None
            measurements = None

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                measurements = _extract_frame_measurements(landmarks, width, height)
                frame_records.append({
                    "frame_number": frame_number,
                    "timestamp_seconds": timestamp_seconds,
                    **measurements,
                })
                detected_count += 1

            annotated = _draw_front_overlay(frame, landmarks, measurements)
            temp_writer.write(annotated)
            frame_number += 1

    finally:
        cap.release()
        temp_writer.release()
        landmarker.close()

    if frame_number == 0:
        if temp_path.exists():
            temp_path.unlink()
        raise ValueError("The uploaded video contains no readable frames.")

    try:
        feature_frame, valid_interval_count = _make_feature_row(frame_records)

        model = joblib.load(MODEL_PATH)
        model_features = getattr(model, "feature_names_in_", None)
        if model_features is not None and list(model_features) != FEATURE_COLUMNS:
            raise ValueError(
                "Saved model feature order does not match the notebook's "
                "seven-feature configuration. Do not continue until checked."
            )

        prediction = str(model.predict(feature_frame)[0]).lower()
        probabilities = model.predict_proba(feature_frame)[0]
        class_probabilities = {
            str(class_name).lower(): float(probability)
            for class_name, probability in zip(model.classes_, probabilities)
        }

        bad_probability = class_probabilities.get("bad", 0.0)
        good_probability = class_probabilities.get("good", 0.0)

        # Add the final model result panel to every annotated frame.
        input_video = cv2.VideoCapture(str(temp_path))
        final_writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width + 360, height),
        )
        if not input_video.isOpened() or not final_writer.isOpened():
            input_video.release()
            final_writer.release()
            raise RuntimeError("Could not create the final annotated output video.")

        try:
            while True:
                ok, annotated_frame = input_video.read()
                if not ok:
                    break
                final_frame = _write_result_panel(
                    annotated_frame,
                    prediction,
                    bad_probability,
                    good_probability,
                )
                final_writer.write(final_frame)
        finally:
            input_video.release()
            final_writer.release()

    finally:
        if temp_path.exists():
            temp_path.unlink()

    detection_rate = (detected_count / frame_number) * 100.0

    return {
        "prediction": prediction,
        "probabilities": class_probabilities,
        "features": feature_frame.iloc[0].to_dict(),
        "total_frames": frame_number,
        "detected_frames": detected_count,
        "detection_rate_percent": round(detection_rate, 2),
        "valid_temporal_interval_count": valid_interval_count,
        "output_video": str(output_path),
    }
