
import streamlit as st
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

st.set_page_config(page_title="WebRTC Camera Test", layout="wide")

st.title("WebRTC Camera Test")
st.write("This test displays the camera without YOLO or posture detection.")

class CameraProcessor(VideoProcessorBase):

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        return av.VideoFrame.from_ndarray(image, format="bgr24")


webrtc_streamer(
    key="camera-test",
    video_processor_factory=CameraProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)
