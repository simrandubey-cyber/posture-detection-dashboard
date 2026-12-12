"""
Side-view posture prediction module.

Uses the same YOLO inference settings, four-point feature calculations,
70% feature-coverage quality control, and saved sklearn pipeline as the
side-view training notebook.
"""

from pathlib import Path
import shutil
import subprocess

import cv2
import joblib
import numpy as np
import pandas as pd
from ultralytics import YOLO


# Project folders: this file is expected at Dashboard_project/prediction/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "annotated_videos"

YOLO_MODEL_PATH = MODEL_DIR / "best.pt"
CLASSIFIER_PACKAGE_PATH = MODEL_DIR / "posture_model_package.joblib"

# Values copied from the side-view training notebook
YOLO_CONFIDENCE = 0.15
YOLO_IMAGE_SIZE = 640
KEYPOINT_CONFIDENCE_THRESHOLD = 0.40
POINT_DRAW_THRESHOLD = 0.25
LINE_DRAW_THRESHOLD = 0.40
MIN_FEATURE_COVERAGE_PERCENT = 70.0

FEATURE_COLUMNS = [
    "distance_P1_P2_norm_mean",
    "distance_P2_P3_norm_mean",
    "distance_P3_P4_norm_mean",
    "angle_P1_P2_deg_mean",
    "angle_P2_P3_deg_mean",
    "angle_P3_P4_deg_mean",
    "overall_inclination_deg_mean",
    "curvature_P2_norm_mean",
    "curvature_P3_norm_mean",
]

FEATURE_BASE_NAMES = [
    "distance_P1_P2_norm",
    "distance_P2_P3_norm",
    "distance_P3_P4_norm",
    "angle_P1_P2_deg",
    "angle_P2_P3_deg",
    "angle_P3_P4_deg",
    "overall_inclination_deg",
    "curvature_P2_norm",
    "curvature_P3_norm",
]


def _calculate_distance(p1, p2):
    return np.linalg.norm(p2 - p1)


def _calculate_angle(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return np.degrees(np.arctan2(dy, dx))


def _calculate_curvature(p1, point, p4):
    chord_length = _calculate_distance(p1, p4)

    if chord_length == 0:
        return np.nan

    cross_product = abs(
        (p4[0] - p1[0]) * (p1[1] - point[1])
        - (p1[0] - point[0]) * (p4[1] - p1[1])
    )
    return cross_product / chord_length


def _extract_frame_features(keypoints, width, height):
    """Reproduce extract_frame_features() from the training notebook."""
    row = {}

    for i in range(4):
        row[f"P{i + 1}_confidence"] = float(keypoints[i, 2])

    points = keypoints[:, :2]
    valid = keypoints[:, 2] >= KEYPOINT_CONFIDENCE_THRESHOLD

    for i in range(4):
        if valid[i]:
            row[f"P{i + 1}_x_norm"] = points[i, 0] / width
            row[f"P{i + 1}_y_norm"] = points[i, 1] / height
        else:
            row[f"P{i + 1}_x_norm"] = np.nan
            row[f"P{i + 1}_y_norm"] = np.nan

    for i in range(3):
        if valid[i] and valid[i + 1]:
            distance = _calculate_distance(points[i], points[i + 1])
            angle = _calculate_angle(points[i], points[i + 1])

            row[f"distance_P{i + 1}_P{i + 2}_px"] = distance
            row[f"distance_P{i + 1}_P{i + 2}_norm"] = distance / height
            row[f"angle_P{i + 1}_P{i + 2}_deg"] = angle
        else:
            row[f"distance_P{i + 1}_P{i + 2}_px"] = np.nan
            row[f"distance_P{i + 1}_P{i + 2}_norm"] = np.nan
            row[f"angle_P{i + 1}_P{i + 2}_deg"] = np.nan

    if all(valid):
        row["overall_inclination_deg"] = _calculate_angle(
            points[0], points[3]
        )
        curvature_p2 = _calculate_curvature(
            points[0], points[1], points[3]
        )
        curvature_p3 = _calculate_curvature(
            points[0], points[2], points[3]
        )
        row["curvature_P2_norm"] = curvature_p2 / height
        row["curvature_P3_norm"] = curvature_p3 / height
    else:
        row["overall_inclination_deg"] = np.nan
        row["curvature_P2_norm"] = np.nan
        row["curvature_P3_norm"] = np.nan

    row["valid_keypoint_count"] = int(np.sum(valid))
    return row


def _empty_frame_features():
    row = {
        "P1_confidence": np.nan,
        "P2_confidence": np.nan,
        "P3_confidence": np.nan,
        "P4_confidence": np.nan,
        "P1_x_norm": np.nan,
        "P1_y_norm": np.nan,
        "P2_x_norm": np.nan,
        "P2_y_norm": np.nan,
        "P3_x_norm": np.nan,
        "P3_y_norm": np.nan,
        "P4_x_norm": np.nan,
        "P4_y_norm": np.nan,
        "overall_inclination_deg": np.nan,
        "curvature_P2_norm": np.nan,
        "curvature_P3_norm": np.nan,
        "valid_keypoint_count": 0,
    }

    for i in range(3):
        row[f"distance_P{i + 1}_P{i + 2}_px"] = np.nan
        row[f"distance_P{i + 1}_P{i + 2}_norm"] = np.nan
        row[f"angle_P{i + 1}_P{i + 2}_deg"] = np.nan

    return row


def _draw_spine_overlay(frame, keypoints):
    """Use the training notebook's drawing thresholds and colours."""
    for i in range(len(keypoints) - 1):
        x1, y1, c1 = keypoints[i]
        x2, y2, c2 = keypoints[i + 1]

        if c1 >= LINE_DRAW_THRESHOLD and c2 >= LINE_DRAW_THRESHOLD:
            cv2.line(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 255),
                4,
            )

    for i, (x, y, confidence) in enumerate(keypoints):
        if confidence < POINT_DRAW_THRESHOLD:
            continue

        x, y = int(x), int(y)
        color = (
            (0, 255, 0)
            if confidence >= LINE_DRAW_THRESHOLD
            else (0, 0, 255)
        )

        cv2.circle(frame, (x, y), 9, color, -1)
        cv2.circle(frame, (x, y), 12, (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"P{i + 1}: {confidence:.2f}",
            (x + 12, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    cv2.putText(
        frame,
        "SIDE-VIEW SPINE KEYPOINT DETECTION",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    # FIX: the frame is drawn on in place, and is now also returned.
    # live_webrtc.py did "image = side._draw_spine_overlay(image, ...)";
    # the old implicit "return None" replaced the camera image with None,
    # which raised inside recv() and permanently stopped the WebRTC stream
    # as soon as the first spine keypoints were detected.
    return frame


def _load_models():
    missing = [
        str(path)
        for path in (YOLO_MODEL_PATH, CLASSIFIER_PACKAGE_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Required model file(s) not found:\n" + "\n".join(missing)
        )

    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    package = joblib.load(CLASSIFIER_PACKAGE_PATH)

    if not isinstance(package, dict) or "model" not in package:
        raise ValueError("The posture model package has an unexpected format.")

    classifier = package["model"]
    package_features = list(package.get("feature_columns", []))

    if package_features != FEATURE_COLUMNS:
        raise ValueError(
            "Feature columns in posture_model_package.joblib do not match "
            "the expected training-notebook feature order.\n"
            f"Package: {package_features}\nExpected: {FEATURE_COLUMNS}"
        )

    return yolo_model, classifier


def predict_side_video(video_path, output_dir=None, convert_h264=True):
    """
    Predict Good/Bad posture from one side-view video.

    Returns a dictionary containing prediction, probabilities, features,
    coverage, frame counts, and the annotated output-video path.
    """
    video_path = Path(video_path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    yolo_model, classifier = _load_models()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 30.0
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read the video's frame dimensions.")

    destination_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else REPORT_DIR
    )
    destination_dir.mkdir(parents=True, exist_ok=True)

    raw_output_path = (
        destination_dir / f"{video_path.stem}_side_annotated.mp4"
    )

    writer = cv2.VideoWriter(
        str(raw_output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {raw_output_path}")

    frame_rows = []
    total_frames = 0
    detected_frames = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            total_frames += 1

            prediction_result = yolo_model.predict(
                source=frame,
                imgsz=YOLO_IMAGE_SIZE,
                conf=YOLO_CONFIDENCE,
                verbose=False,
            )[0]

            keypoints = np.full((4, 3), np.nan, dtype=float)

            if (
                prediction_result.keypoints is not None
                and len(prediction_result.keypoints.data) > 0
            ):
                detected = (
                    prediction_result.keypoints.data[0]
                    .cpu()
                    .numpy()
                )
                if detected.shape == (4, 3):
                    keypoints = detected

            if np.isfinite(keypoints).all():
                detected_frames += 1
                frame_features = _extract_frame_features(
                    keypoints, width, height
                )
                _draw_spine_overlay(frame, keypoints)
            else:
                frame_features = _empty_frame_features()
                cv2.putText(
                    frame,
                    "SPINE KEYPOINTS NOT DETECTED",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            frame_rows.append(frame_features)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()

    if total_frames == 0:
        raise RuntimeError("The input video contains no readable frames.")

    frame_df = pd.DataFrame(frame_rows)

    # Same video-level means and valid-frame counts as the notebook.
    feature_values = {}
    feature_coverage = {}

    for base_name in FEATURE_BASE_NAMES:
        values = frame_df[base_name].dropna()
        coverage = len(values) / total_frames * 100.0

        feature_coverage[base_name] = round(coverage, 2)
        feature_values[f"{base_name}_mean"] = (
            float(values.mean()) if len(values) > 0 else np.nan
        )

        # Same 70% feature-by-feature quality-control rule.
        if coverage < MIN_FEATURE_COVERAGE_PERCENT:
            feature_values[f"{base_name}_mean"] = np.nan

    # Keep exactly the saved package's feature order.
    input_row = pd.DataFrame(
        [[feature_values[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    if input_row.isna().all(axis=1).iloc[0]:
        raise ValueError(
            "No usable spine features were extracted from this video. "
            "The prediction was stopped rather than guessing a posture."
        )

    predicted_label = str(classifier.predict(input_row)[0]).lower()
    probabilities_array = classifier.predict_proba(input_row)[0]
    class_names = [str(name).lower() for name in classifier.classes_]

    probabilities = {
        class_name: float(probability)
        for class_name, probability in zip(class_names, probabilities_array)
    }

    final_output_path = raw_output_path

    # Optional H.264 conversion for easier browser/dashboard playback.
    ffmpeg_path = shutil.which("ffmpeg")
    if convert_h264 and ffmpeg_path:
        h264_path = destination_dir / (
            f"{video_path.stem}_side_annotated_H264.mp4"
        )
        command = [
            ffmpeg_path,
            "-y",
            "-i",
            str(raw_output_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(h264_path),
        ]
        conversion = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if conversion.returncode == 0 and h264_path.exists():
            final_output_path = h264_path

    return {
        "prediction": predicted_label,
        "probabilities": probabilities,
        "features": feature_values,
        "feature_coverage_percent": feature_coverage,
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "detection_rate_percent": round(
            detected_frames / total_frames * 100.0, 2
        ),
        "output_video": str(final_output_path),
    }
