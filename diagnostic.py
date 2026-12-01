import streamlit as st

st.title("Deployment Diagnostic")
st.success("Streamlit is running successfully!")

st.write("Python version:", __import__("sys").version)
st.write("Streamlit version:", st.__version__)

st.info("TensorFlow is intentionally not imported in this test.")
