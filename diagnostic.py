import streamlit as st
import sys

st.title("TensorFlow Deployment Test")
st.write("Python:", sys.version)

st.write("Importing TensorFlow...")

import tensorflow as tf

st.success("TensorFlow imported successfully!")
st.write("TensorFlow version:", tf.__version__)
