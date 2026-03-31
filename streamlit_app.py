import streamlit as st
import pandas as pd
import plotly.express as px
import cv2
from deepface import DeepFace
import time

# ------------------------------
# Streamlit App
# ------------------------------
st.title("Live Face Emotion Detection Dashboard")

# Placeholder for webcam image
frame_placeholder = st.empty()

# Placeholder for plots
pie_placeholder = st.empty()
bar_placeholder = st.empty()
line_placeholder = st.empty()
top_emotion_placeholder = st.empty()

# Initialize dataframe
df = pd.DataFrame(columns=["timestamp", "emotion", "confidence"])

# Emotion color map
color_map = {"happy": "green", "sad": "blue", "angry": "red", "surprise": "orange", "neutral": "gray", "fear": "purple", "disgust": "brown"}

# Open webcam
cap = cv2.VideoCapture(0)
stframe = st.empty()

# Run live detection
while True:
    ret, frame = cap.read()
    if not ret:
        st.write("Failed to grab frame")
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    try:
        # Analyze emotion using DeepFace
        result = DeepFace.analyze(rgb_frame, actions=["emotion"], enforce_detection=False)
        dominant_emotion = result["dominant_emotion"].lower()
        confidence = result["emotion"][dominant_emotion]

        # Append to dataframe
        df = pd.concat([df, pd.DataFrame([{
            "timestamp": pd.Timestamp.now(),
            "emotion": dominant_emotion,
            "confidence": confidence
        }])], ignore_index=True)

        # Display webcam frame
        frame_placeholder.image(rgb_frame, channels="RGB")

        # --------------------------
        # Pie Chart - Emotion Counts
        # --------------------------
        fig1 = px.pie(
            df['emotion'].value_counts().reset_index(),
            names='index',
            values='emotion',
            title="Emotion Counts",
            color='index',
            color_discrete_map=color_map
        )
        pie_placeholder.plotly_chart(fig1, use_container_width=True)

        # --------------------------
        # Bar Chart - Average Confidence
        # --------------------------
        confidence_avg = df.groupby('emotion')['confidence'].mean().reset_index()
        fig2 = px.bar(
            confidence_avg,
            x='emotion',
            y='confidence',
            title="Average Emotion Confidence",
            color='emotion',
            color_discrete_map=color_map
        )
        bar_placeholder.plotly_chart(fig2, use_container_width=True)

        # --------------------------
        # Line Chart - Confidence Over Time
        # --------------------------
        fig3 = px.line(
            df,
            x='timestamp',
            y='confidence',
            color='emotion',
            title="Emotion Confidence Over Time",
            markers=True
        )
        line_placeholder.plotly_chart(fig3, use_container_width=True)

        # --------------------------
        # Top Emotion
        # --------------------------
        if len(df) > 0:
            top_emotion = df['emotion'].value_counts().idxmax()
            top_emotion_placeholder.markdown(f"### Most frequent emotion: **{top_emotion.capitalize()}**")

    except Exception as e:
        st.write(f"Detection error: {e}")

    # Small delay to reduce CPU usage
    time.sleep(0.5)
