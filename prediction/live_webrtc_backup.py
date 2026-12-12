
import time
import threading
import queue
from collections import deque

import av
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import joblib

from prediction import front_prediction as front
from prediction import side_prediction as side
from collections import deque

from prediction import side_prediction as side


# --------------------------------------------------
# COMMON SETTINGS
# --------------------------------------------------

WINDOW_SECONDS = 5
PREDICTION_INTERVAL = 1

FRONT_PROCESSING_INTERVAL = 0.1


# --------------------------------------------------
# FRONT CAMERA PROCESSOR
# MediaPipe + Logistic Regression
# UNCHANGED
# --------------------------------------------------

class FrontCameraProcessor:

    def __init__(self):

        self.lock = threading.Lock()

        self.model = joblib.load(front.MODEL_PATH)

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(front.LANDMARKER_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = (
            mp.tasks.vision.PoseLandmarker.create_from_options(options)
        )

        self.records = deque()

        self.start_time = time.perf_counter()
        self.last_prediction_time = 0
        self.last_timestamp_ms = -1
        self.frame_number = 0
        self.last_processing_time = 0

        self.prediction = "Collecting data..."
        self.good_probability = None
        self.bad_probability = None

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        current_time = time.perf_counter()
        elapsed = current_time - self.start_time

        if (
            current_time - self.last_processing_time
            >= FRONT_PROCESSING_INTERVAL
        ):

            self.last_processing_time = current_time

            height, width = image.shape[:2]

            timestamp_ms = max(
                int(elapsed * 1000),
                self.last_timestamp_ms + 1
            )

            self.last_timestamp_ms = timestamp_ms

            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            rgb_image = np.ascontiguousarray(rgb_image)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_image
            )

            result = self.landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            landmarks = None

            if result.pose_landmarks:

                landmarks = result.pose_landmarks[0]

                measurements = front._extract_frame_measurements(
                    landmarks,
                    width,
                    height
                )

                self.frame_number += 1

                self.records.append({
                    "frame_number": self.frame_number,
                    "timestamp_seconds": elapsed,
                    **measurements
                })

                image = front._draw_front_overlay(
                    image,
                    landmarks,
                    measurements
                )

            while (
                self.records
                and elapsed - self.records[0]["timestamp_seconds"]
                > WINDOW_SECONDS
            ):
                self.records.popleft()

            if (
                elapsed >= WINDOW_SECONDS
                and elapsed - self.last_prediction_time
                >= PREDICTION_INTERVAL
            ):

                self.last_prediction_time = elapsed

                try:

                    if len(self.records) >= 2:

                        feature_frame, valid_intervals = (
                            front._make_feature_row(
                                list(self.records)
                            )
                        )

                        if valid_intervals > 0:

                            feature_frame = feature_frame[
                                front.FEATURE_COLUMNS
                            ]

                            prediction = self.model.predict(
                                feature_frame
                            )[0]

                            probabilities = self.model.predict_proba(
                                feature_frame
                            )[0]

                            classes = list(self.model.classes_)

                            self.prediction = str(prediction)

                            self.good_probability = None
                            self.bad_probability = None

                            for class_name, probability in zip(
                                classes,
                                probabilities
                            ):

                                if str(class_name).lower() == "good":
                                    self.good_probability = float(
                                        probability
                                    )

                                elif str(class_name).lower() == "bad":
                                    self.bad_probability = float(
                                        probability
                                    )

                except ValueError:
                    self.prediction = (
                        "Collecting valid posture data..."
                    )

                except Exception as error:
                    self.prediction = (
                        f"Prediction error: {error}"
                    )

        cv2.putText(
            image,
            f"Front: {self.prediction}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if self.good_probability is not None:

            cv2.putText(
                image,
                f"Good: {self.good_probability * 100:.1f}%",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        if self.bad_probability is not None:

            cv2.putText(
                image,
                f"Bad: {self.bad_probability * 100:.1f}%",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# --------------------------------------------------
# SIDE CAMERA PROCESSOR
# YOLO + RANDOM FOREST
# BACKGROUND PROCESSING
# --------------------------------------------------


class SideCameraProcessor:
    def __init__(self):
        self.yolo_model, self.classifier = side._load_models()

        self.frame_queue = queue.Queue(maxsize=1)
        self.lock = threading.Lock()

        self.latest_keypoints = np.full((4, 3), np.nan, dtype=float)
        self.latest_prediction = "Waiting for detection"
        self.latest_confidence = 0.0
        self.latest_probabilities = {}

        self.records = deque()
        self.window_seconds = 5.0
        self.prediction_interval = 1.0
        self.last_prediction_time = 0.0

        self.last_error = None

        self.worker = threading.Thread(
            target=self._background_worker,
            daemon=True
        )
        self.worker.start()

    def _background_worker(self):
        while True:
            frame, frame_time = self.frame_queue.get()

            try:
                self._process_frame(frame, frame_time)
                self.last_error = None

            except Exception as error:
                self.last_error = str(error)

            finally:
                self.frame_queue.task_done()

    def _process_frame(self, frame, frame_time):
        # Run YOLO on the original frame, using the same settings
        # as the uploaded-video prediction module.
        results = self.yolo_model.predict(
            source=frame,
            imgsz=side.YOLO_IMAGE_SIZE,
            conf=side.YOLO_CONFIDENCE,
            verbose=False
        )

        keypoints = np.full((4, 3), np.nan, dtype=float)

        if (
            results
            and results[0].keypoints is not None
            and results[0].keypoints.data is not None
            and len(results[0].keypoints.data) > 0
        ):
            detected = (
                results[0].keypoints.data[0]
                .cpu()
                .numpy()
            )

            if detected.shape == (4, 3):
                keypoints = detected.astype(float)

        height, width = frame.shape[:2]

        # Keep feature extraction consistent with side_prediction.py.
        if np.isfinite(keypoints).all():
            features = side._extract_frame_features(
                keypoints,
                width,
                height
            )
        else:
            features = side._empty_frame_features()

        base_columns = [
            column.removesuffix("_mean")
            for column in side.FEATURE_COLUMNS
        ]

        feature_record = {
            name: features.get(name, np.nan)
            for name in base_columns
        }

        with self.lock:
            self.latest_keypoints = keypoints.copy()

            self.records.append({
                "time": frame_time,
                "features": feature_record
            })

            # Retain only the latest five seconds.
            while (
                self.records
                and frame_time - self.records[0]["time"]
                > self.window_seconds
            ):
                self.records.popleft()

            should_predict = (
                frame_time - self.last_prediction_time
                >= self.prediction_interval
            )

            if should_predict:
                self.last_prediction_time = frame_time
                records_snapshot = list(self.records)

            else:
                records_snapshot = None

        if records_snapshot is not None:
            self._update_prediction(records_snapshot)

    def _update_prediction(self, records_snapshot):
        if not records_snapshot:
            return

        feature_frame = pd.DataFrame(
            [record["features"] for record in records_snapshot]
        )

        final_values = {}
        minimum_coverage = side.MIN_FEATURE_COVERAGE_PERCENT

        for column in [
            name.removesuffix("_mean")
            for name in side.FEATURE_COLUMNS
        ]:
            values = pd.to_numeric(
                feature_frame[column],
                errors="coerce"
            )

            coverage = (
                values.notna().mean() * 100
                if len(values) > 0
                else 0
            )

            if coverage >= minimum_coverage:
                final_values[column + "_mean"] = values.mean()
            else:
                final_values[column + "_mean"] = np.nan

        model_input = pd.DataFrame(
            [[final_values[column] for column in side.FEATURE_COLUMNS]],
            columns=side.FEATURE_COLUMNS
        )

        if model_input.isna().all(axis=1).iloc[0]:
            with self.lock:
                self.latest_prediction = "Insufficient keypoints"
                self.latest_confidence = 0.0
                self.latest_probabilities = {}
            return

        prediction = self.classifier.predict(model_input)[0]

        probabilities = {}
        confidence = 0.0

        if hasattr(self.classifier, "predict_proba"):
            probability_values = self.classifier.predict_proba(
                model_input
            )[0]

            classes = self.classifier.classes_

            probabilities = {
                str(label): float(probability)
                for label, probability in zip(
                    classes,
                    probability_values
                )
            }

            confidence = float(np.max(probability_values))

        with self.lock:
            self.latest_prediction = str(prediction).upper()
            self.latest_confidence = confidence
            self.latest_probabilities = probabilities

    def recv(self, video_frame):
        # Always return the current camera frame.
        image = video_frame.to_ndarray(format="bgr24")
        current_time = time.time()

        # Send a copy to the background worker.
        frame_for_processing = image.copy()

        try:
            self.frame_queue.put_nowait(
                (frame_for_processing, current_time)
            )
        except queue.Full:
            # Drop the older waiting frame and keep the newest one.
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.task_done()
            except queue.Empty:
                pass

            try:
                self.frame_queue.put_nowait(
                    (frame_for_processing, current_time)
                )
            except queue.Full:
                pass

        with self.lock:
            keypoints = self.latest_keypoints.copy()
            prediction = self.latest_prediction
            confidence = self.latest_confidence
            error = self.last_error

        # Make invalid keypoints safe for the drawing function.
        safe_keypoints = keypoints.copy()

        for index in range(4):
            if not np.isfinite(safe_keypoints[index]).all():
                safe_keypoints[index] = [0.0, 0.0, 0.0]

        # Draw the points that are available. The drawing function
        # applies its own confidence thresholds to points and lines.
        if np.any(
            safe_keypoints[:, 2] >= side.POINT_DRAW_THRESHOLD
        ):
            image = side._draw_spine_overlay(
                image,
                safe_keypoints
            )

        # Display the latest prediction on the current camera image.
        cv2.rectangle(
            image,
            (10, 10),
            (430, 75),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            image,
            f"Side posture: {prediction}",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            image,
            f"Confidence: {confidence * 100:.1f}%",
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        if error:
            cv2.putText(
                image,
                "Processing error - check terminal",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


    # --------------------------------------------------
    # CAMERA CALLBACK
    # This function should return quickly.
    # --------------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        elapsed = time.perf_counter() - self.start_time

        # Send the newest frame to the worker.
        # If an old frame is waiting, replace it.
        try:

            self.frame_queue.put_nowait(
                (image.copy(), elapsed)
            )

        except queue.Full:

            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.frame_queue.put_nowait(
                    (image.copy(), elapsed)
                )
            except queue.Full:
                pass

        # Read the latest completed YOLO result.
        with self.state_lock:

            if self.last_annotated_image is not None:
                output_image = self.last_annotated_image.copy()
            else:
                output_image = image.copy()

            prediction = self.prediction
            good_probability = self.good_probability
            bad_probability = self.bad_probability

        # Display prediction information.
        cv2.putText(
            output_image,
            f"Side: {prediction}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if good_probability is not None:

            cv2.putText(
                output_image,
                f"Good: {good_probability * 100:.1f}%",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        if bad_probability is not None:

            cv2.putText(
                output_image,
                f"Bad: {bad_probability * 100:.1f}%",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            output_image,
            format="bgr24"
        )

    # --------------------------------------------------
    # BACKGROUND YOLO WORKER
    # --------------------------------------------------

    def _background_worker(self):

        while True:

            image, elapsed = self.frame_queue.get()

            try:

                self._process_side_frame(
                    image,
                    elapsed
                )

            except Exception as error:

                with self.state_lock:

                    self.prediction = (
                        f"Side processing error: {error}"
                    )

                    self.last_annotated_image = image.copy()

                print("Side worker error:", error)

    # --------------------------------------------------
    # PROCESS ONE FRAME
    # --------------------------------------------------

    def _process_side_frame(self, image, elapsed):

        height, width = image.shape[:2]

        # Resize input to reduce YOLO workload.
        resized_image = cv2.resize(
            image,
            (640, 360),
            interpolation=cv2.INTER_AREA
        )

        # YOLO inference happens only in this worker.
        yolo_result = self.yolo_model.predict(
            source=resized_image,
            imgsz=640,
            conf=side.YOLO_CONFIDENCE,
            verbose=False,
            device="cpu"
        )[0]

        keypoints = np.full(
            (4, 3),
            np.nan
        )

        if (
            yolo_result.keypoints is not None
            and yolo_result.keypoints.data is not None
            and len(yolo_result.keypoints.data) > 0
        ):

            detected_points = (
                yolo_result.keypoints.data[0].cpu().numpy()
            )

            if detected_points.shape == (4, 3):

                detected_points[:, 0] *= width / 640
                detected_points[:, 1] *= height / 360

                keypoints = detected_points

        # Feature extraction and spine overlay.
        if np.isfinite(keypoints).all():

            features = side._extract_frame_features(
                keypoints,
                width,
                height
            )

            annotated_image = side._draw_spine_overlay(
                image.copy(),
                keypoints
            )

        else:

            features = side._empty_frame_features()

            annotated_image = image.copy()

        # Add measurements to rolling five-second window.
        self.records.append({
            "timestamp": elapsed,
            **features
        })

        while (
            self.records
            and elapsed - self.records[0]["timestamp"]
            > WINDOW_SECONDS
        ):

            self.records.popleft()

        # Random Forest prediction.
        if (
            elapsed >= WINDOW_SECONDS
            and elapsed - self.last_prediction_time
            >= PREDICTION_INTERVAL
        ):

            self.last_prediction_time = elapsed

            feature_data = pd.DataFrame(
                list(self.records)
            )

            feature_values = {}

            for base_name in side.FEATURE_BASE_NAMES:

                values = feature_data[base_name].dropna()

                coverage = (
                    len(values) / len(feature_data) * 100
                    if len(feature_data) > 0
                    else 0
                )

                if (
                    coverage
                    >= side.MIN_FEATURE_COVERAGE_PERCENT
                ):

                    feature_values[
                        base_name + "_mean"
                    ] = values.mean()

                else:

                    feature_values[
                        base_name + "_mean"
                    ] = np.nan

            model_input = pd.DataFrame(
                [[
                    feature_values[column]
                    for column in side.FEATURE_COLUMNS
                ]],
                columns=side.FEATURE_COLUMNS
            )

            if model_input.notna().sum().sum() == 0:

                prediction = (
                    "Collecting valid spine measurements..."
                )

                good_probability = None
                bad_probability = None

            else:

                prediction = str(
                    self.classifier.predict(model_input)[0]
                )

                probabilities = (
                    self.classifier.predict_proba(model_input)[0]
                )

                classes = list(self.classifier.classes_)

                good_probability = None
                bad_probability = None

                for class_name, probability in zip(
                    classes,
                    probabilities
                ):

                    if str(class_name).lower() == "good":

                        good_probability = float(probability)

                    elif str(class_name).lower() == "bad":

                        bad_probability = float(probability)

            with self.state_lock:

                self.prediction = prediction
                self.good_probability = good_probability
                self.bad_probability = bad_probability

        # Publish latest annotated frame.
        with self.state_lock:

            self.last_annotated_image = annotated_image.copy()
