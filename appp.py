import streamlit as st
import cv2
from deepface import DeepFace
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import time
import os

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="AI Emotion Monitoring System", layout="wide")
st.title("🔍 AI Emotion Detection & Analytics Dashboard")

CSV_FILE = "emotion_log.csv"

# ------------------------------
# FUNCTION: LOG EMOTION
# ------------------------------
def log_emotion(emotion, confidence):
    new_data = pd.DataFrame([[datetime.now(), emotion, confidence]],
                            columns=["Timestamp", "Emotion", "Confidence"])

    if os.path.exists(CSV_FILE):
        new_data.to_csv(CSV_FILE, mode="a", header=False, index=False)
    else:
        new_data.to_csv(CSV_FILE, mode="w", header=True, index=False)

# ------------------------------
# SIDEBAR NAVIGATION
# ------------------------------
mode = st.sidebar.radio("Navigation",
                        ["🎥 Live Emotion Detection", "📊 Analytics Dashboard"])

# ------------------------------
# LIVE EMOTION DETECTION
# ------------------------------
if mode == "🎥 Live Emotion Detection":

    if "run" not in st.session_state:
        st.session_state.run = False

    col1, col2 = st.columns(2)

    if col1.button("Start Camera"):
        st.session_state.run = True

    if col2.button("Stop Camera"):
        st.session_state.run = False

    frame_placeholder = st.empty()

    if st.session_state.run:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()

        if ret:
            try:
                result = DeepFace.analyze(
                    frame,
                    actions=['emotion'],
                    enforce_detection=False
                )

                dominant_emotion = result[0]['dominant_emotion']
                confidence = result[0]['emotion'][dominant_emotion]

                log_emotion(dominant_emotion, confidence)

                cv2.putText(frame,
                            f"{dominant_emotion} ({confidence:.2f}%)",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2)

            except Exception as e:
                st.error(f"Error: {e}")

            frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        cap.release()
        time.sleep(0.1)
        st.rerun()

# ------------------------------
# ANALYTICS DASHBOARD
# ------------------------------
else:

    st.subheader("📊 Emotion Analytics Dashboard")

    if not os.path.exists(CSV_FILE):
        st.warning("No emotion_log.csv found! Start detection first.")
        st.stop()

    df = pd.read_csv(CSV_FILE)

    if df.empty:
        st.warning("No data available yet.")
        st.stop()

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])

    # Sidebar Filter
    st.sidebar.header("Filters")

    emotion_filter = st.sidebar.multiselect(
        "Select Emotion",
        options=df["Emotion"].unique(),
        default=df["Emotion"].unique()
    )

    filtered_df = df[df["Emotion"].isin(emotion_filter)]

    # KPIs
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(filtered_df))
    col2.metric("Unique Emotions", filtered_df["Emotion"].nunique())

    if not filtered_df.empty:
        col3.metric("Most Frequent Emotion",
                    filtered_df["Emotion"].mode()[0])
    else:
        col3.metric("Most Frequent Emotion", "N/A")

    # Emotion Distribution
    st.subheader("Emotion Distribution")

    emotion_counts = filtered_df["Emotion"].value_counts()

    fig1, ax1 = plt.subplots()
    emotion_counts.plot(kind='bar', ax=ax1)
    st.pyplot(fig1)

    # Trend Over Time
    st.subheader("Emotion Trend Over Time")

    trend = filtered_df.set_index("Timestamp")
    trend = trend.resample("1Min").count()

    fig2, ax2 = plt.subplots()
    trend["Emotion"].plot(ax=ax2)
    st.pyplot(fig2)

    # Confidence Histogram
    st.subheader("Confidence Score Distribution")

    fig3, ax3 = plt.subplots()
    filtered_df["Confidence"].hist(bins=20, ax=ax3)
    st.pyplot(fig3)

    # Download
    st.download_button(
        "Download Emotion Report",
        filtered_df.to_csv(index=False),
        "emotion_report.csv",
        "text/csv"
    )
