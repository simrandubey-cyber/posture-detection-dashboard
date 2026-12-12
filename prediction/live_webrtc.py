import time
import threading
import queue
import traceback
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
#
# FREEZE FIX (see FIX_REPORT.md):
#   * recv() used "image = side._draw_spine_overlay(...)". That function
#     drew in place and returned None, so the first frame with spine
#     keypoints turned "image" into None. recv() raised, and
#     streamlit-webrtc permanently stops its processing thread on the
#     first exception from recv(). The browser then keeps showing the
#     last frame: a freeze a few seconds after start (model warm-up +
#     first confident detection).
#   * recv() now draws in place, never lets an exception escape, and
#     always returns the live camera frame.
#   * The YOLO worker logs full tracebacks, restarts itself if it
#     ever dies, and stops cleanly when the stream ends (on_ended).
# --------------------------------------------------

SIDE_LOG_EVERY_SECONDS = 10.0


class SideCameraProcessor:
    def __init__(self):
        self.yolo_model, self.classifier = side._load_models()

        # Bounded queue: holds only the newest frame waiting for YOLO.
        self.frame_queue = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.latest_keypoints = np.full((4, 3), np.nan, dtype=float)
        self.latest_prediction = "Waiting for detection"
        self.latest_confidence = 0.0
        self.latest_probabilities = {}

        self.records = deque()
        self.window_seconds = 5.0
        self.prediction_interval = 1.0
        self.last_prediction_time = 0.0
        self.recv_count = 0

        self.last_error = None

        # Diagnostics (read with get_status()).
        self.processed_count = 0
        self.prediction_count = 0
        self.dropped_count = 0
        self.recv_error_count = 0
        self.worker_restarts = 0
        self.last_inference_ms = 0.0
        self.last_processed_time = None
        self._last_log_time = time.time()
        self._last_log_recv = 0
        self._last_log_processed = 0

        self.worker = None
        self._start_worker()

    # ---------------- worker management ----------------

    def _start_worker(self):
        self.worker = threading.Thread(
            target=self._background_worker,
            name="SideYoloWorker",
            daemon=True
        )
        self.worker.start()

    def _ensure_worker_alive(self):
        if self.stop_event.is_set():
            return
        if self.worker is None or not self.worker.is_alive():
            self.worker_restarts += 1
            print(
                "SIDE WORKER: background thread was not running - "
                f"restarting (restart #{self.worker_restarts})",
                flush=True
            )
            self._start_worker()

    def on_ended(self):
        """Called by streamlit-webrtc when the stream stops."""
        self.stop_event.set()
        try:
            self.frame_queue.put_nowait(None)
        except queue.Full:
            pass

    def _background_worker(self):
        while not self.stop_event.is_set():
            try:
                item = self.frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                if item is None:
                    continue

                frame, frame_time = item
                self._process_frame(frame, frame_time)

                with self.lock:
                    self.last_error = None

            except Exception as error:
                with self.lock:
                    self.last_error = f"{type(error).__name__}: {error}"
                print(
                    "SIDE WORKER ERROR (thread keeps running):",
                    flush=True
                )
                traceback.print_exc()
                time.sleep(0.05)  # avoid a tight error loop

            finally:
                self.frame_queue.task_done()

    # ---------------- YOLO + features (worker thread) ----------------

    def _process_frame(self, frame, frame_time):
        # Run YOLO on the original frame, using the same settings
        # as the uploaded-video prediction module.
        inference_start = time.perf_counter()

        results = self.yolo_model.predict(
            source=frame,
            imgsz=side.YOLO_IMAGE_SIZE,
            conf=side.YOLO_CONFIDENCE,
            verbose=False
        )

        inference_ms = (time.perf_counter() - inference_start) * 1000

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
            self.processed_count += 1
            self.last_inference_ms = inference_ms
            self.last_processed_time = time.time()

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
            self.prediction_count += 1

    # ---------------- diagnostics ----------------

    def get_status(self):
        with self.lock:
            return {
                "recv": self.recv_count,
                "processed": self.processed_count,
                "predictions": self.prediction_count,
                "dropped": self.dropped_count,
                "recv_errors": self.recv_error_count,
                "worker_alive": bool(
                    self.worker is not None and self.worker.is_alive()
                ),
                "worker_restarts": self.worker_restarts,
                "inference_ms": round(self.last_inference_ms, 1),
                "prediction": self.latest_prediction,
                "error": self.last_error,
            }

    def _log_status(self, current_time):
        if current_time - self._last_log_time < SIDE_LOG_EVERY_SECONDS:
            return

        span = current_time - self._last_log_time
        with self.lock:
            recv_fps = (self.recv_count - self._last_log_recv) / span
            yolo_fps = (
                self.processed_count - self._last_log_processed
            ) / span
            self._last_log_recv = self.recv_count
            self._last_log_processed = self.processed_count
            stale = (
                None if self.last_processed_time is None
                else current_time - self.last_processed_time
            )
            line = (
                f"SIDE STATUS: camera {recv_fps:.1f} fps | "
                f"YOLO {yolo_fps:.1f} fps "
                f"({self.last_inference_ms:.0f} ms) | "
                f"predictions {self.prediction_count} | "
                f"last={self.latest_prediction} | "
                f"dropped {self.dropped_count} | "
                f"recv errors {self.recv_error_count}"
            )
        self._last_log_time = current_time
        if stale is not None and stale > 5:
            line += f" | WARNING: no YOLO result for {stale:.0f}s"
        print(line, flush=True)

    # ---------------- WebRTC callback ----------------

    def _submit_frame(self, image, current_time):
        # Send a copy to the background worker (recv draws on "image").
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
                self.dropped_count += 1
            except queue.Empty:
                pass

            try:
                self.frame_queue.put_nowait(
                    (frame_for_processing, current_time)
                )
            except queue.Full:
                pass

    def recv(self, video_frame):
        # Always return the current camera frame.
        image = video_frame.to_ndarray(format="bgr24")

        try:
            self._annotate(image)
        except Exception:
            # Never let an exception escape recv(): streamlit-webrtc
            # stops the whole stream on the first one (= frozen video).
            self.recv_error_count += 1
            if self.recv_error_count <= 5 or self.recv_error_count % 100 == 0:
                print(
                    f"SIDE recv() error #{self.recv_error_count} "
                    "(frame passed through unannotated):",
                    flush=True
                )
                traceback.print_exc()
            image = video_frame.to_ndarray(format="bgr24")

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    def _annotate(self, image):
        current_time = time.time()

        self.recv_count += 1

        self._ensure_worker_alive()
        self._submit_frame(image, current_time)
        self._log_status(current_time)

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
        # It draws IN PLACE on "image" - do not assign its return value.
        if np.any(
            safe_keypoints[:, 2] >= side.POINT_DRAW_THRESHOLD
        ):
            side._draw_spine_overlay(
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
