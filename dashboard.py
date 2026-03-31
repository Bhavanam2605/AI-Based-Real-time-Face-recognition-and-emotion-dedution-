import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="Emotion Analytics Dashboard", layout="wide")
st.title("📊 Real-Time Emotion Analytics Dashboard")

# ------------------------------
# LOAD CSV
# ------------------------------
try:
    df = pd.read_csv("emotion_log.csv")
except FileNotFoundError:
    st.error("No emotion_log.csv found! Run main_camera.py first.")
    st.stop()

if df.empty:
    st.warning("No data available yet. Run main_camera.py first.")
    st.stop()

# ------------------------------
# SAFE TIMESTAMP PARSING
# ------------------------------
# Try exact format first
timestamp_formats = ["%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"]

parsed = None
for fmt in timestamp_formats:
    try:
        parsed = pd.to_datetime(df["Timestamp"], format=fmt, errors="coerce")
        if parsed.notna().all():
            break
    except:
        continue

if parsed is None:
    # fallback to inference if all fail
    parsed = pd.to_datetime(df["Timestamp"], errors="coerce", infer_datetime_format=True)

df["Timestamp"] = parsed
df = df.dropna(subset=["Timestamp"])

# ------------------------------
# SIDEBAR FILTER
# ------------------------------
st.sidebar.header("Filters")
emotion_filter = st.sidebar.multiselect(
    "Select Emotion",
    options=df["Emotion"].unique(),
    default=df["Emotion"].unique()
)
filtered_df = df[df["Emotion"].isin(emotion_filter)]

# ------------------------------
# KPIs
# ------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Total Records", len(filtered_df))
col2.metric("Unique Emotions", filtered_df["Emotion"].nunique())
col3.metric(
    "Most Frequent Emotion",
    filtered_df["Emotion"].mode()[0] if not filtered_df.empty else "N/A"
)

# ------------------------------
# EMOTION DISTRIBUTION
# ------------------------------
st.subheader("Emotion Distribution")
emotion_counts = filtered_df["Emotion"].value_counts()

fig1, ax1 = plt.subplots()
emotion_counts.plot(kind="bar", color="skyblue", ax=ax1)
ax1.set_xlabel("Emotion")
ax1.set_ylabel("Count")
ax1.set_title("Emotion Count")
st.pyplot(fig1)

# ------------------------------
# TREND OVER TIME
# ------------------------------
st.subheader("Emotion Trend Over Time")
trend = filtered_df.set_index("Timestamp").resample("1Min").count()

fig2, ax2 = plt.subplots()
trend["Emotion"].plot(ax=ax2, color="green")
ax2.set_xlabel("Time")
ax2.set_ylabel("Emotion Count")
ax2.set_title("Emotion Trend (per minute)")
st.pyplot(fig2)

# ------------------------------
# CONFIDENCE DISTRIBUTION
# ------------------------------
st.subheader("Confidence Score Distribution")
fig3, ax3 = plt.subplots()
filtered_df["Confidence"].hist(bins=20, ax=ax3, color="orange")
ax3.set_xlabel("Confidence")
ax3.set_ylabel("Frequency")
ax3.set_title("Confidence Distribution")
st.pyplot(fig3)

# ------------------------------
# DOWNLOAD DATA
# ------------------------------
st.download_button(
    "Download Filtered Emotion Report",
    filtered_df.to_csv(index=False),
    "emotion_report.csv",
    "text/csv"
)
