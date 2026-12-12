
import streamlit as st
import sys
import uuid
from pathlib import Path
import subprocess
import imageio_ffmpeg

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# --------------------------------------------------
# PREDICTION IMPORTS
# --------------------------------------------------

from streamlit_webrtc import webrtc_streamer

from prediction.front_prediction import predict_front_video
from prediction.side_prediction import predict_side_video

from prediction.live_webrtc import (
    FrontCameraProcessor,
    SideCameraProcessor
)


# --------------------------------------------------
# REPORT FOLDERS
# --------------------------------------------------

REPORTS_DIR = PROJECT_ROOT / "reports"
UPLOAD_DIR = REPORTS_DIR / "uploaded_videos"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Industrial Posture Monitoring",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Industrial Worker Posture Monitoring")
st.caption("Computer-Vision-Based Posture Monitoring System")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "front_result" not in st.session_state:
    st.session_state.front_result = None

if "side_result" not in st.session_state:
    st.session_state.side_result = None


# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

front_status = (
    "Processed" if st.session_state.front_result else "Waiting"
)

side_status = (
    "Processed" if st.session_state.side_result else "Waiting"
)

overall_status = (
    "Completed"
    if st.session_state.front_result and st.session_state.side_result
    else "Waiting"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Front Video", front_status)

with col2:
    st.metric("Side Video", side_status)

with col3:
    st.metric("Detection Status", overall_status)

st.divider()


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Video Upload",
    "Live Detection",
    "Results",
    "Model Management"
])


# --------------------------------------------------
# VIDEO CONVERSION
# --------------------------------------------------

def convert_to_h264(video_path):

    if not video_path:
        raise ValueError("No output video path was provided.")

    source = Path(video_path)

    if not source.exists():
        raise FileNotFoundError(
            f"Output video not found: {source}"
        )

    converted = source.with_name(
        source.stem + "_h264.mp4"
    )

    if (
        converted.exists()
        and converted.stat().st_mtime >= source.stat().st_mtime
    ):
        return str(converted)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", str(source),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(converted)
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True
    )

    return str(converted)


# --------------------------------------------------
# DISPLAY PREDICTIONS
# --------------------------------------------------

def display_prediction(camera_name, result):

    st.subheader(f"{camera_name} Prediction")

    prediction = str(result["prediction"]).upper()
    probabilities = result["probabilities"]

    if prediction == "GOOD":
        st.success(f"Prediction: {prediction} POSTURE")
    else:
        st.error(f"Prediction: {prediction} POSTURE")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Good Posture Probability",
            f"{probabilities['good'] * 100:.1f}%"
        )

    with col2:
        st.metric(
            "Bad Posture Probability",
            f"{probabilities['bad'] * 100:.1f}%"
        )

    st.write("**Detection Information**")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Frames",
            result["total_frames"]
        )

    with col2:
        st.metric(
            "Detected Frames",
            result["detected_frames"]
        )

    with col3:
        st.metric(
            "Detection Rate",
            f"{result['detection_rate_percent']:.1f}%"
        )

    if "feature_coverage_percent" in result:

        with st.expander("Feature Coverage"):
            st.json(result["feature_coverage_percent"])

    with st.expander("Extracted Features"):
        st.json(result["features"])

    output_video = result.get("output_video")

    if output_video and Path(output_video).exists():

        st.write("**Annotated Output Video**")

        try:
            h264_video = convert_to_h264(output_video)
            st.video(h264_video)

        except Exception as error:
            st.error(f"Video conversion failed: {error}")

    else:
        st.warning("Annotated output video was not found.")


# --------------------------------------------------
# TAB 1: VIDEO UPLOAD
# --------------------------------------------------

with tab1:

    st.header("Video-Based Posture Detection")

    st.write(
        "Upload videos recorded from both camera views."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Front Camera Video")

        front_video = st.file_uploader(
            "Upload Front View",
            type=["mp4", "avi", "mov"],
            key="front_video"
        )

        if front_video:
            st.success("Front video uploaded successfully")
            st.video(front_video)

    with col2:

        st.subheader("Side Camera Video")

        side_video = st.file_uploader(
            "Upload Side View",
            type=["mp4", "avi", "mov"],
            key="side_video"
        )

        if side_video:
            st.success("Side video uploaded successfully")
            st.video(side_video)

    st.divider()

    if front_video and side_video:

        st.success(
            "Both videos are ready for processing."
        )

        if st.button(
            "Start Posture Detection",
            type="primary"
        ):

            front_path = (
                UPLOAD_DIR
                / f"front_{uuid.uuid4().hex}"
                f"{Path(front_video.name).suffix}"
            )

            side_path = (
                UPLOAD_DIR
                / f"side_{uuid.uuid4().hex}"
                f"{Path(side_video.name).suffix}"
            )

            front_path.write_bytes(
                front_video.getvalue()
            )

            side_path.write_bytes(
                side_video.getvalue()
            )

            st.session_state.front_result = None
            st.session_state.side_result = None

            try:

                with st.spinner(
                    "Processing front camera video..."
                ):

                    st.session_state.front_result = (
                        predict_front_video(str(front_path))
                    )

                st.success(
                    "Front camera processing completed."
                )

            except Exception as error:

                st.error(
                    f"Front camera error: {error}"
                )

            try:

                with st.spinner(
                    "Processing side camera video..."
                ):

                    st.session_state.side_result = (
                        predict_side_video(str(side_path))
                    )

                st.success(
                    "Side camera processing completed."
                )

            except Exception as error:

                st.error(
                    f"Side camera error: {error}"
                )

            st.rerun()

    else:

        st.warning(
            "Please upload both front and side videos."
        )

    if (
        st.session_state.front_result
        or st.session_state.side_result
    ):

        st.divider()
        st.header("Prediction Results")

        if st.session_state.front_result:

            display_prediction(
                "Front Camera",
                st.session_state.front_result
            )

        if st.session_state.side_result:

            st.divider()

            display_prediction(
                "Side Camera",
                st.session_state.side_result
            )


# --------------------------------------------------
# TAB 2: LIVE DETECTION
# --------------------------------------------------

with tab2:

    st.header("Live Posture Detection")

    # Original camera IDs - unchanged

    FRONT_CAMERA_ID = (
        "f500bb3d8b7d367df18850f28259c22b1ca5804941cd1da0452cfda4d338222b"
    )

    SIDE_CAMERA_ID = (
        "104ea9897ccd6ef2f44a5b893edbedbf2bc0f2371d1ac5e67b8f198642addb72"
    )

    col1, col2 = st.columns(2)

    # ----------------------------------------------
    # FRONT CAMERA
    # ----------------------------------------------

    with col1:

        st.subheader("Front Camera - EasyCamera")

        if "front_live_processor" not in st.session_state:

            st.session_state.front_live_processor = (
                FrontCameraProcessor()
            )

        front_processor = (
            st.session_state.front_live_processor
        )

        def front_callback(frame):
            return front_processor.recv(frame)

        front_ctx = webrtc_streamer(

            key="front-camera-test",

            media_stream_constraints={

                "video": {
                    "deviceId": {
                        "exact": FRONT_CAMERA_ID
                    }
                },

                "audio": False
            },

            video_frame_callback=front_callback
        )

  
    # ----------------------------------------------
    # SIDE CAMERA
    # YOLO + RANDOM FOREST
    # ----------------------------------------------

    with col2:

        st.subheader("Side Camera - Logitech C270")

        if "side_live_processor" not in st.session_state:

            st.session_state.side_live_processor = (
                SideCameraProcessor()
            )

        side_processor = (
            st.session_state.side_live_processor
        )

        def side_callback(frame):
            return side_processor.recv(frame)

        side_ctx = webrtc_streamer(
            key="side-camera-test",
            media_stream_constraints={
                "video": {
                    "deviceId": {
                        "exact": SIDE_CAMERA_ID
                    }
                },
                "audio": False
            },
            video_frame_callback=side_callback,
            async_processing=True
        )


# --------------------------------------------------
# TAB 3: RESULTS
# --------------------------------------------------

with tab3:

    st.header("Detection Results")

    if (
        st.session_state.front_result
        or st.session_state.side_result
    ):

        if st.session_state.front_result:

            display_prediction(
                "Front Camera",
                st.session_state.front_result
            )

        if st.session_state.side_result:

            display_prediction(
                "Side Camera",
                st.session_state.side_result
            )

    else:

        st.info(
            "Upload and process videos to see results here."
        )


# --------------------------------------------------
# TAB 4: MODEL MANAGEMENT
# --------------------------------------------------

with tab4:

    st.header("Model Management")

    st.info(
        "Notebook and trained-model upload and replacement "
        "will be added here."
    )
