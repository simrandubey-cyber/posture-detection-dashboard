
import streamlit as st
from streamlit_webrtc import webrtc_streamer

st.set_page_config(
    page_title="Dual Camera Test",
    layout="wide"
)

st.title("Dual Camera Connection Test")

FRONT_CAMERA_ID = "f500bb3d8b7d367df18850f28259c22b1ca5804941cd1da0452cfda4d338222b"

SIDE_CAMERA_ID = "104ea9897ccd6ef2f44a5b893edbedbf2bc0f2371d1ac5e67b8f198642addb72"

col1, col2 = st.columns(2)

with col1:
    st.subheader("Front Camera - EasyCamera")

    front_ctx = webrtc_streamer(
        key="front-camera-test",
        media_stream_constraints={
            "video": {
                "deviceId": {"exact": FRONT_CAMERA_ID}
            },
            "audio": False
        },
        video_frame_callback=lambda frame: frame
    )

with col2:
    st.subheader("Side Camera - Logitech C270")

    side_ctx = webrtc_streamer(
        key="side-camera-test",
        media_stream_constraints={
            "video": {
                "deviceId": {"exact": SIDE_CAMERA_ID}
            },
            "audio": False
        },
        video_frame_callback=lambda frame: frame
    )
