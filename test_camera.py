import streamlit as st
import cv2
import time

st.title("Camera Test")

# Open camera ONLY ONCE
if "cap" not in st.session_state:
    st.session_state.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap = st.session_state.cap

frame_placeholder = st.empty()

ret, frame = cap.read()

if ret:
    frame_placeholder.image(frame, channels="BGR")
else:
    st.error("Camera frame not received")

time.sleep(0.03)
