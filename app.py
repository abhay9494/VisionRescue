import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import tempfile
import numpy as np
import os
from PIL import Image
from datetime import datetime
import smtplib
from email.message import EmailMessage
import time
import base64
from pathlib import Path

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="VisionRescue | Accident Detection System",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — Premium Dark UI
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  :root {
    --primary:   #ef4444;
    --primary-d: #b91c1c;
    --accent:    #f97316;
    --bg:        #0a0a0f;
    --surface:   #12121a;
    --surface2:  #1a1a28;
    --border:    #2a2a3d;
    --text:      #e2e8f0;
    --muted:     #94a3b8;
    --success:   #10b981;
    --warning:   #f59e0b;
  }

  html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background: var(--bg) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text) !important;
  }

  /* Hero Banner */
  .hero-banner {
    background: linear-gradient(135deg, #1a0000 0%, #0a0a0f 40%, #12001a 100%);
    border: 1px solid #3d0000;
    border-radius: 20px;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 30%, rgba(239,68,68,0.08) 0%, transparent 60%);
    pointer-events: none;
  }
  .hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ef4444, #f97316, #fbbf24);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.1;
  }
  .hero-subtitle {
    color: var(--muted);
    font-size: 1rem;
    margin-top: 0.5rem;
    font-weight: 400;
  }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.3);
    color: #10b981;
    border-radius: 50px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 1rem;
  }
  .pulse-dot {
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
    animation: pulse 1.5s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.4; transform: scale(0.8); }
  }

  /* Metric Cards */
  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    transition: border-color 0.3s, transform 0.2s;
  }
  .metric-card:hover {
    border-color: var(--primary);
    transform: translateY(-2px);
  }
  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--primary);
  }
  .metric-label {
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 0.2rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
  }
  [data-testid="stSidebar"] * {
    color: var(--text) !important;
  }

  /* Section headers */
  .section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text);
    margin: 1.5rem 0 0.8rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
  }
  .section-icon {
    font-size: 1.3rem;
  }

  /* Alert Boxes */
  .alert-accident {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(185,28,28,0.08));
    border: 1px solid rgba(239,68,68,0.4);
    border-left: 4px solid #ef4444;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    animation: flash-border 1s ease-in-out 3;
  }
  @keyframes flash-border {
    0%, 100% { border-left-color: #ef4444; }
    50%       { border-left-color: #fbbf24; }
  }
  .alert-safe {
    background: rgba(16,185,129,0.08);
    border: 1px solid rgba(16,185,129,0.25);
    border-left: 4px solid #10b981;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
  }

  /* Progress bar overrides */
  .stProgress > div > div > div > div {
    background: linear-gradient(90deg, #ef4444, #f97316) !important;
  }

  /* Button styling */
  .stButton > button {
    background: linear-gradient(135deg, #ef4444, #b91c1c) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.6rem 1.5rem !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
  }
  .stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 20px rgba(239,68,68,0.3) !important;
  }

  /* File uploader */
  [data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 12px !important;
  }
  [data-testid="stFileUploader"]:hover {
    border-color: var(--primary) !important;
  }

  /* Radio */
  .stRadio > div {
    background: var(--surface2) !important;
    border-radius: 10px !important;
    padding: 0.5rem !important;
  }

  /* Input boxes */
  .stTextInput > div > div > input {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
  }

  /* Expander */
  .streamlit-expanderHeader {
    background: var(--surface2) !important;
    border-radius: 8px !important;
  }

  /* Image containers */
  .video-frame-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
  }

  /* Log entry */
  .log-entry {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 0.5rem 0;
    border-bottom: 1px solid rgba(42,42,61,0.5);
    font-size: 0.85rem;
  }
  .log-time { color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
  .log-badge-accident { background: rgba(239,68,68,0.2); color: #ef4444; padding: 1px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }
  .log-badge-safe { background: rgba(16,185,129,0.15); color: #10b981; padding: 1px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }

  /* Scrollable log */
  .log-container {
    max-height: 280px;
    overflow-y: auto;
    padding: 0.5rem;
    scrollbar-width: thin;
    scrollbar-color: var(--border) transparent;
  }

  /* Hide Streamlit branding */
  #MainMenu, footer { visibility: hidden; }
  header[data-testid="stHeader"] { background: transparent; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CNN Model Definition (matches saved .pth)
# ─────────────────────────────────────────────
class AccidentCNN(nn.Module):
    def __init__(self):
        super(AccidentCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 13 * 13, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ─────────────────────────────────────────────
# Session State Defaults
# ─────────────────────────────────────────────
if "total_frames"    not in st.session_state: st.session_state.total_frames    = 0
if "accident_count"  not in st.session_state: st.session_state.accident_count  = 0
if "alert_log"       not in st.session_state: st.session_state.alert_log       = []
if "emails_sent"     not in st.session_state: st.session_state.emails_sent     = 0
if "model_loaded"    not in st.session_state: st.session_state.model_loaded    = False
if "prob_buffer"     not in st.session_state: st.session_state.prob_buffer     = []


# ─────────────────────────────────────────────
# Load Model (cached)
# ─────────────────────────────────────────────
MODEL_PATH = "saved_models/accident_model.pth"

@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    device = torch.device("cpu")
    model = AccidentCNN()
    try:
        state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Model load error: {e}")
        return None


# ─────────────────────────────────────────────
# Frame Preprocessing
# ─────────────────────────────────────────────
def preprocess_frame(frame: np.ndarray) -> torch.Tensor:
    img = cv2.resize(frame, (250, 250))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    img = np.transpose(img, (2, 0, 1))
    return torch.tensor(img, dtype=torch.float32).unsqueeze(0)


# ─────────────────────────────────────────────
# Email Alert
# ─────────────────────────────────────────────
def send_email_alert(image_path: str, email_cfg: dict) -> bool:
    try:
        msg = EmailMessage()
        msg["Subject"] = "🚨 Accident Alert — VisionRescue Detection System"
        msg["From"]    = email_cfg["sender"]
        msg["To"]      = email_cfg["recipient"]
        msg.set_content(
            f"An accident has been detected at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.\n"
            "Please check the attached frame and take immediate action.\n\n"
            "— VisionRescue Monitoring System"
        )
        with open(image_path, "rb") as f:
            msg.add_attachment(
                f.read(), maintype="image", subtype="jpeg",
                filename=os.path.basename(image_path)
            )
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(email_cfg["sender"], email_cfg["password"])
            smtp.send_message(msg)
        return True
    except Exception as e:
        st.warning(f"⚠️ Email alert failed: {e}")
        return False


# ─────────────────────────────────────────────
# Video Processing Loop
# ─────────────────────────────────────────────
def run_detection(video_source, threshold: float, cooldown: int,
                  enable_email: bool, email_cfg: dict, skip_frames: int = 2):
    model = load_model()
    if model is None:
        st.error("❌ Model not found! Please ensure `saved_models/accident_model.pth` exists.")
        return

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        st.error("❌ Unable to open video source.")
        return

    os.makedirs("accident_frames", exist_ok=True)
    st.toast("⏳ Video processing started...", icon="⏳")
    
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_progress = None
    if total_video_frames > 0:
        video_progress = st.progress(0, text="Processing video frames...")

    # UI placeholders
    col_vid, col_stats = st.columns([3, 1])
    with col_vid:
        frame_placeholder = st.empty()
    with col_stats:
        prob_placeholder  = st.empty()
        label_placeholder = st.empty()
        frames_placeholder = st.empty()

    log_placeholder   = st.empty()
    stop_btn          = st.button("⏹ Stop Detection", key="stop_btn")

    last_alert_time   = 0
    frame_idx         = 0
    st.session_state.total_frames   = 0
    st.session_state.accident_count = 0
    st.session_state.prob_buffer    = []

    while cap.isOpened():
        if stop_btn:
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        
        if video_progress and total_video_frames > 0:
            prog = min(frame_idx / total_video_frames, 1.0)
            video_progress.progress(prog, text=f"Processing frame {frame_idx} of {total_video_frames}")
            
        if frame_idx % max(1, skip_frames) != 0:
            continue

        st.session_state.total_frames += 1
        img_tensor = preprocess_frame(frame)

        with torch.no_grad():
            outputs = model(img_tensor)
            probs   = F.softmax(outputs, dim=1)
            raw_prob = probs[0][1].item()
            
        st.session_state.prob_buffer.append(raw_prob)
        if len(st.session_state.prob_buffer) > 10:
            st.session_state.prob_buffer.pop(0)
            
        no_acc_prob = sum(st.session_state.prob_buffer) / len(st.session_state.prob_buffer)

        is_accident = no_acc_prob < 0.50
        
        if is_accident:
            label = "🚨 Accident Happened"
            display_prob = 1.0 - no_acc_prob
        else:
            label = "✅ No accident occured"
            display_prob = no_acc_prob
            
        color_bgr   = (0, 0, 220) if is_accident else (0, 200, 80)

        if is_accident:
            st.session_state.accident_count += 1

        # Draw on frame
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 60), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.putText(
            frame,
            f"{'ACCIDENT DETECTED!' if is_accident else 'NO ACCIDENT'} ({display_prob:.1%})",
            (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_bgr, 2, cv2.LINE_AA,
        )

        # Display video
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, use_column_width=True)

        # Stats panel
        prob_placeholder.progress(display_prob)
        label_placeholder.markdown(
            f"<div class='{'alert-accident' if is_accident else 'alert-safe'}'>"
            f"<b>{label}</b><br>"
            f"<span style='color:var(--muted);font-size:0.9rem'>Confidence: {display_prob:.1%}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        frames_placeholder.markdown(
            f"<div style='margin-top:0.5rem'>"
            f"<div class='metric-card'><div class='metric-value'>{st.session_state.total_frames}</div>"
            f"<div class='metric-label'>Frames Analyzed</div></div>"
            f"<div class='metric-card' style='margin-top:0.5rem'>"
            f"<div class='metric-value' style='color:#ef4444'>{st.session_state.accident_count}</div>"
            f"<div class='metric-label'>Accidents Flagged</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Alert logic
        current_time = time.time()
        frame_path = ""
        if is_accident and (current_time - last_alert_time) > cooldown:
            timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
            frame_path = f"accident_frames/accident_{timestamp}.jpg"
            cv2.imwrite(frame_path, frame)

            # Email
            if enable_email and all(email_cfg.values()):
                if send_email_alert(frame_path, email_cfg):
                    st.session_state.emails_sent += 1
            last_alert_time = current_time

        # Log event for every processed frame
        st.session_state.alert_log.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "prob": display_prob,
            "path": frame_path,
            "is_accident": is_accident
        })
        if len(st.session_state.alert_log) > 500:
            st.session_state.alert_log.pop(0)

        # Update log display
        log_html = "<div class='log-container'>"
        for entry in reversed(st.session_state.alert_log[-20:]):
            badge = "<span class='log-badge-accident'>ACCIDENT</span>" if entry.get("is_accident") else "<span class='log-badge-safe'>NO ACCIDENT</span>"
            log_html += (
                f"<div class='log-entry'>"
                f"<span class='log-time'>{entry['time']}</span>"
                f"{badge}"
                f"<span style='color:var(--muted)'>{entry['prob']:.1%} confidence</span>"
                f"</div>"
            )
        log_html += "</div>"
        log_placeholder.markdown(log_html, unsafe_allow_html=True)

    cap.release()
    if video_progress:
        video_progress.empty()
    st.toast("✅ Video processing completed!", icon="✅")
    st.success("✅ Detection complete. All frames processed.")


# ═══════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0'>
      <div style='font-size:2.5rem'>🚨</div>
      <div style='font-weight:700;font-size:1.1rem;color:#ef4444'>VisionRescue</div>
      <div style='color:#64748b;font-size:0.78rem;margin-top:2px'>AI-Powered Accident Detection</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ⚙️ Detection Settings")
    threshold = st.slider(
        "Detection Threshold", min_value=0.40, max_value=0.95,
        value=0.70, step=0.05,
        help="Probability above which a frame is classified as an accident",
    )
    cooldown = st.slider(
        "Alert Cooldown (seconds)", min_value=3, max_value=60,
        value=8, step=1,
        help="Minimum gap between successive alerts to avoid spam",
    )
    skip_frames = st.slider(
        "Process Every Nth Frame", min_value=1, max_value=10,
        value=2, step=1,
        help="Skip frames for faster processing (higher = faster but less accurate)",
    )

    st.divider()

    st.markdown("### 📧 Email Alert Settings")
    enable_email = st.toggle("Enable Email Alerts", value=True)
    if enable_email:
        sender_email  = st.text_input("Sender Gmail",       value="",  key="sender")
        app_password  = st.text_input("Gmail App Password",  value="", type="password", key="apppass")
        recip_email   = st.text_input("Recipient Email",    value="",     key="recip")
        st.caption("💡 Use a [Gmail App Password](https://support.google.com/accounts/answer/185833), not your regular password.")
    else:
        sender_email = app_password = recip_email = ""

    email_cfg = {
        "sender":    sender_email,
        "password":  app_password,
        "recipient": recip_email,
    }

    st.divider()

    # Live stats in sidebar
    st.markdown("### 📊 Session Stats")
    col1, col2 = st.columns(2)
    col1.metric("Frames", st.session_state.total_frames)
    col2.metric("Accidents", st.session_state.accident_count)
    st.metric("Emails Sent", st.session_state.emails_sent)

    if st.button("🔄 Reset Stats", key="reset_stats"):
        st.session_state.total_frames   = 0
        st.session_state.accident_count = 0
        st.session_state.alert_log      = []
        st.session_state.emails_sent    = 0
        st.rerun()


# ═══════════════════════════════════════════════
# MAIN PAGE
# ═══════════════════════════════════════════════

# Hero Banner
model_exists = os.path.exists(MODEL_PATH)
model_size_kb = round(os.path.getsize(MODEL_PATH) / 1024) if model_exists else 0

st.markdown(f"""
<div class='hero-banner'>
  <h1 class='hero-title'>🚨 VisionRescue</h1>
  <p class='hero-subtitle'>Real-Time Road Accident Detection powered by Deep Learning CNN · OpenCV · Streamlit</p>
  <div class='status-pill'>
    <div class='pulse-dot'></div>
    {'System Online · Model Loaded (' + str(model_size_kb) + ' KB)' if model_exists else '⚠ Model file not found — see instructions below'}
  </div>
</div>
""", unsafe_allow_html=True)

# Top Metric Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>CNN</div><div class='metric-label'>Model Type</div></div>", unsafe_allow_html=True)
with c2:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>250×250</div><div class='metric-label'>Input Size</div></div>", unsafe_allow_html=True)
with c3:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{int(threshold*100)}%</div><div class='metric-label'>Threshold</div></div>", unsafe_allow_html=True)
with c4:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{cooldown}s</div><div class='metric-label'>Alert Cooldown</div></div>", unsafe_allow_html=True)

# Model Warning
if not model_exists:
    st.markdown("""
    <div style='background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.4);
                border-radius:12px;padding:1.2rem;margin:1rem 0'>
      <b style='color:#f59e0b'>⚠️ Model Not Found</b>
      <p style='color:#94a3b8;margin:0.5rem 0 0'>
        Place <code style='color:#fbbf24'>accident_model.pth</code> in the
        <code style='color:#fbbf24'>saved_models/</code> folder, then refresh this page.
        The model file is stored in Git LFS — run <code>git lfs pull</code> to download it.
      </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Input Mode Tabs ──────────────────────────────
tab1, tab2, tab3 = st.tabs(["📹 Upload Video", "📡 Live CCTV Stream", "📋 Detection Log"])

with tab1:
    st.markdown("<div class='section-header'><span class='section-icon'>📹</span> Upload & Analyze Video</div>", unsafe_allow_html=True)
    st.caption("Upload a dashcam or CCTV recording to run accident detection frame-by-frame.")

    uploaded_file = st.file_uploader(
        "Drop your video file here",
        type=["mp4", "avi", "mov", "mkv", "m4v"],
        help="Supported formats: MP4, AVI, MOV, MKV",
        key="video_uploader",
    )

    if uploaded_file:
        col_prev, col_btn = st.columns([3, 1])
        with col_prev:
            st.video(uploaded_file)
        with col_btn:
            st.markdown(f"""
            <div class='metric-card' style='margin-bottom:0.8rem'>
              <div class='metric-value' style='font-size:1.2rem'>{uploaded_file.name[:18]}</div>
              <div class='metric-label'>File Name</div>
            </div>
            <div class='metric-card'>
              <div class='metric-value' style='font-size:1.2rem'>{round(uploaded_file.size / 1e6, 1)} MB</div>
              <div class='metric-label'>File Size</div>
            </div>
            """, unsafe_allow_html=True)

        if st.button("🚀 Start Detection", key="start_upload", disabled=not model_exists):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
                tfile.write(uploaded_file.read())
                tmp_path = tfile.name

            st.markdown("<div class='section-header'><span class='section-icon'>🔍</span> Live Analysis</div>", unsafe_allow_html=True)
            run_detection(
                tmp_path, threshold, cooldown,
                enable_email, email_cfg, skip_frames,
            )
    else:
        st.markdown("""
        <div style='background:var(--surface2);border:1px solid var(--border);border-radius:14px;
                    padding:2rem;text-align:center;margin-top:1rem'>
          <div style='font-size:3rem'>🎬</div>
          <div style='color:var(--muted);margin-top:0.5rem'>Upload a video file to begin detection</div>
          <div style='color:#475569;font-size:0.8rem;margin-top:0.3rem'>MP4 · AVI · MOV · MKV supported</div>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.markdown("<div class='section-header'><span class='section-icon'>📡</span> Live CCTV / IP Camera Stream</div>", unsafe_allow_html=True)
    st.caption("Connect to an RTSP/HTTP stream from a CCTV camera or IP webcam.")

    ip_examples = [
        "rtsp://192.168.1.64:554/stream",
        "http://192.168.1.64:8080/video",
        "0  (for local webcam)",
    ]
    with st.expander("📖 Stream URL Examples", expanded=False):
        for ex in ip_examples:
            st.code(ex)

    stream_url = st.text_input(
        "CCTV / IP Camera URL",
        placeholder="rtsp://192.168.x.x:554/stream  or  0 for webcam",
        key="stream_url_input",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        use_webcam = st.checkbox("Use Local Webcam (device 0)", key="use_webcam")
    with col_b:
        cam_index = st.number_input("Camera Index", min_value=0, max_value=10, value=0, step=1, key="cam_idx")

    if st.button("📡 Connect & Start Stream", key="start_stream", disabled=not model_exists):
        if use_webcam:
            source = int(cam_index)
        elif stream_url.strip().isdigit():
            source = int(stream_url.strip())
        elif stream_url.strip():
            source = stream_url.strip()
        else:
            st.warning("⚠️ Please enter a stream URL or enable webcam mode.")
            source = None

        if source is not None:
            st.markdown("<div class='section-header'><span class='section-icon'>🔴</span> Live Stream Analysis</div>", unsafe_allow_html=True)
            run_detection(
                source, threshold, cooldown,
                enable_email, email_cfg, skip_frames,
            )

with tab3:
    st.markdown("<div class='section-header'><span class='section-icon'>📋</span> Accident Detection Log</div>", unsafe_allow_html=True)

    if not st.session_state.alert_log:
        st.markdown("""
        <div style='background:var(--surface2);border:1px solid var(--border);border-radius:14px;
                    padding:2rem;text-align:center'>
          <div style='font-size:2.5rem'>📋</div>
          <div style='color:var(--muted);margin-top:0.5rem'>No accidents detected yet</div>
          <div style='color:#475569;font-size:0.8rem'>Alerts will appear here as detection runs</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"**{len(st.session_state.alert_log)} events** recorded this session")

        log_html = "<div class='log-container' style='max-height:500px'>"
        for i, entry in enumerate(reversed(st.session_state.alert_log)):
            badge = "<span class='log-badge-accident'>ACCIDENT</span>" if entry.get("is_accident") else "<span class='log-badge-safe'>NO ACCIDENT</span>"
            path_str = f"<span style='color:#475569;font-size:0.75rem'>{entry['path']}</span>" if entry.get('path') else ""
            log_html += (
                f"<div class='log-entry'>"
                f"<span style='color:#64748b;font-size:0.8rem;min-width:30px'>#{len(st.session_state.alert_log)-i}</span>"
                f"<span class='log-time'>{entry['time']}</span>"
                f"{badge}"
                f"<span style='color:var(--muted)'>{entry['prob']:.1%} confidence</span>"
                f"{path_str}"
                f"</div>"
            )
        log_html += "</div>"
        st.markdown(log_html, unsafe_allow_html=True)

        # Show saved frames
        st.markdown("#### 🖼️ Captured Frames")
        saved = sorted(Path("accident_frames").glob("*.jpg"), reverse=True)[:12]
        if saved:
            cols = st.columns(3)
            for idx, fp in enumerate(saved):
                with cols[idx % 3]:
                    st.image(str(fp), caption=fp.stem, use_column_width=True)


# ── Footer ─────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#334155;font-size:0.8rem;padding:0.5rem'>
  VisionRescue · Accident Detection System · Built with PyTorch &amp; Streamlit
</div>
""", unsafe_allow_html=True)
