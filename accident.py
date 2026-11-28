"""Minimal version of the VisionRescue app (the full UI is app.py).

E-mail settings are read from .env (SENDER_EMAIL, GMAIL_APP_PASSWORD,
RECIPIENT_EMAIL); nothing personal is stored in this file.
"""
import os
import smtplib
import tempfile
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import cv2
import streamlit as st

from detector import (
    PROJECT_DIR, EventTracker, FrameSampler, event_config_for, load_detector, load_env, sample_period,
)

load_env()


@st.cache_resource
def load_model():
    model = load_detector()  # local Qwen3.5 VLM when installed, else the trained CNN
    if model is None:
        st.error("No model found. Run `python download_model.py` or train one with `python train.py`.")
        st.stop()
    return model


def send_email_alert(image_path):
    sender = os.getenv("SENDER_EMAIL", "").strip()
    password = os.getenv("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.getenv("RECIPIENT_EMAIL", "").strip()
    if not (sender and password and recipient):
        st.info("E-mail alert skipped: set SENDER_EMAIL, GMAIL_APP_PASSWORD and RECIPIENT_EMAIL in .env.")
        return

    msg = EmailMessage()
    msg["Subject"] = "🚨 Accident Alert from CCTV Detection System"
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content("An accident has been detected. Please check the attached frame.")
    with open(image_path, "rb") as f:
        msg.add_attachment(f.read(), maintype="image", subtype="jpeg", filename=os.path.basename(image_path))
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(sender, password)
            smtp.send_message(msg)
    except Exception as e:
        st.warning(f"Email alert failed: {e}")


def real_time_detection(video_source, is_live):
    model = load_model()
    tracker = EventTracker(event_config_for(model, cooldown_sec=8.0))
    cap = cv2.VideoCapture(video_source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = None if is_live else (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    # VLM: 1 frame/s (2/s for clips under 8 s), CNN: every 2nd frame
    sampler = FrameSampler(sample_period(model, duration), every=2)
    stframe = st.empty()
    st.markdown("### Detecting... Alerts will be sent on detection.")
    frames_dir = PROJECT_DIR / "accident_frames"
    frames_dir.mkdir(exist_ok=True)

    idx = 0
    start = datetime.now()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1
        t = (datetime.now() - start).total_seconds() if is_live else idx / fps
        if not sampler.take(t):
            continue
        d = tracker.update(t, model.predict(frame))

        label = "Accident" if d.in_event else "No Accident"
        color = (0, 0, 255) if d.in_event else (0, 255, 0)
        cv2.putText(frame, f"{label} ({d.smoothed_prob:.2f})", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        stframe.image(frame, channels="BGR")

        if d.alert:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            frame_path = str(frames_dir / f"accident_{timestamp}.jpg")
            cv2.imwrite(frame_path, frame)
            send_email_alert(frame_path)
            st.image(frame_path, caption="📸 Accident Frame", width="stretch")
            st.error(f"🚨 Accident Detected at {timestamp}.")

    cap.release()
    st.success("✅ Stream ended or camera disconnected.")


st.title("🚗 Real-Time Accident Detection System")

mode = st.radio("Select Input Mode:", ["Upload Video", "Live CCTV"])

if mode == "Upload Video":
    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tfile:
            tfile.write(uploaded_file.getvalue())
        real_time_detection(tfile.name, is_live=False)

elif mode == "Live CCTV":
    ip_address = st.text_input("Enter CCTV Camera IP (e.g., rtsp://ip:port/stream)")
    if st.button("Start Stream"):
        if ip_address:
            real_time_detection(ip_address, is_live=True)
        else:
            st.warning("Please enter a valid CCTV stream address.")
