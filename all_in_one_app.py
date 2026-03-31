import streamlit as st
import cv2
from deepface import DeepFace
import pandas as pd
import plotly.express as px
from datetime import datetime
import time

st.set_page_config(layout="wide")
st.title("🔥 Live Emotion Detection & Analytics Dashboard")

# -----------------------------
# Initialize session state
# -----------------------------
if "emotion_data" not in st.session_state:
    st.session_state.emotion_data = []

# Placeholders for live video and charts
frame_placeholder = st.empty()
col1, col2 = st.columns(2)
pie_placeholder = col1.empty()
bar_placeholder = col2.empty()
line_placeholder = st.empty()

# -----------------------------
# Start camera automatically
# -----------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # 0 = built-in webcam, change if needed

if not cap.isOpened():
    st.error("Cannot open camera")
else:
    while True:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture frame")
            break

        try:
            # Detect face & emotion
            result = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=True)

            if isinstance(result, list):
                result = result[0]

            emotion = result["dominant_emotion"]
            confidence = result["emotion"][emotion]

            # Store last 300 emotion records
            if len(st.session_state.emotion_data) > 300:
                st.session_state.emotion_data.pop(0)

            st.session_state.emotion_data.append({
                "Time": datetime.now(),
                "Emotion": emotion,
                "Confidence": confidence
            })

            # Draw bounding box and emotion
            x, y, w, h = result["region"]["x"], result["region"]["y"], result["region"]["w"], result["region"]["h"]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame,
                        f"{emotion} ({confidence:.1f}%)",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2)
        except:
            pass

        # Display live frame
        frame_placeholder.image(frame, channels="BGR")

        # -----------------------------
        # Update Analytics Dashboard
        # -----------------------------
        if len(st.session_state.emotion_data) > 0:
            df = pd.DataFrame(st.session_state.emotion_data)

            # Bar chart
            emotion_counts = df["Emotion"].value_counts()
            fig_bar = px.bar(
                x=emotion_counts.index,
                y=emotion_counts.values,
                labels={"x": "Emotion", "y": "Count"},
                title="Emotion Distribution (Bar Chart)"
            )
            bar_placeholder.plotly_chart(fig_bar, use_container_width=True)

            # Pie chart
            fig_pie = px.pie(
                names=emotion_counts.index,
                values=emotion_counts.values,
                title="Emotion Distribution (Pie Chart)"
            )
            pie_placeholder.plotly_chart(fig_pie, use_container_width=True)

            # Line chart (emotion changes over time)
            df_time = df.copy()
            df_time["Time"] = pd.to_datetime(df_time["Time"])
            df_time = df_time.set_index("Time")
            df_encoded = pd.get_dummies(df_time["Emotion"])
            df_encoded = df_encoded.resample("2S").sum()
            line_placeholder.line_chart(df_encoded)

        time.sleep(0.2)  # small delay to avoid freezing

cap.release()
