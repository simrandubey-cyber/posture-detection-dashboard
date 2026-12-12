
import streamlit as st
from streamlit_webrtc import webrtc_streamer

st.set_page_config(page_title="Side Camera Callback Test")

st.title("Side Camera - Callback Test")

SIDE_CAMERA_ID = (
    "104ea9897ccd6ef2f44a5b893edbedbf2bc0f2371d1ac5e67b8f198642addb72"
)

def side_callback(frame):
    return frame

webrtc_streamer(
    key="side-callback-test",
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
