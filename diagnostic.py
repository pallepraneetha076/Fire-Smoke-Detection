import streamlit as st

st.title("Deployment Diagnostic")

st.write("Step 1: Streamlit loaded")

import numpy as np
st.write("Step 2: NumPy loaded")

import tensorflow as tf
st.write("Step 3: TensorFlow loaded", tf.__version__)

import cv2
st.write("Step 4: OpenCV loaded", cv2.__version__)

from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
st.write("Step 5: WebRTC loaded")

st.success("All diagnostic imports completed successfully.")
