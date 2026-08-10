# 🚨 VisionRescue — Real-Time Accident Detection System

A deep learning–powered road accident detection system that monitors video feeds (dashcam / CCTV) 
and raises instant alerts when an accident is detected.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 CNN Model | 4-layer Convolutional Neural Network (PyTorch) trained on accident/non-accident frames |
| 🎬 Video Upload | Upload MP4/AVI/MOV recordings for batch analysis |
| 📡 Live CCTV | Connect to RTSP/HTTP IP camera streams or local webcam |
| 📧 Email Alerts | Automatic email with captured frame via Gmail SMTP |
| 🖼️ Frame Capture | Auto-saves flagged frames to `accident_frames/` |
| 📊 Live Stats | Real-time probability meter, frame counter, accident count |
| 📋 Detection Log | Full history of every flagged event with timestamps |

---

## 🚀 Quick Start

### 1. Clone with LFS
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd accident_detection_system
git lfs pull   # downloads the accident_model.pth (~86 MB)
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the App
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** 🎉

---

## ⚙️ Configuration (Sidebar)

| Setting | Default | Description |
|---------|---------|-------------|
| Detection Threshold | 70% | Min accident probability to trigger alert |
| Alert Cooldown | 8 s | Min gap between repeated alerts |
| Process Every Nth Frame | 2 | Skip frames for faster processing |
| Email Alerts | Off | Toggle + configure SMTP credentials |

### Email Setup (optional)
1. Enable 2FA on your Google account
2. Generate a [Gmail App Password](https://support.google.com/accounts/answer/185833)
3. Enter sender Gmail, App Password, and recipient in the sidebar

---

## 🧠 Model Architecture

```
Input (3 × 250 × 250)
  → Conv2d(3→32)   + ReLU + MaxPool2d
  → Conv2d(32→64)  + ReLU + MaxPool2d
  → Conv2d(64→128) + ReLU + MaxPool2d
  → Conv2d(128→256)+ ReLU + MaxPool2d
  → Flatten
  → Linear(256×13×13 → 512) + ReLU + Dropout(0.5)
  → Linear(512 → 2)
Output: [P(No Accident), P(Accident)]
```

---

## 📁 Project Structure

```
VisionRescue/
├── app.py                  ← Enhanced Streamlit app (premium UI)
├── accident.py             ← Original app from repo
├── saved_models/
│   └── accident_model.pth  ← Trained CNN weights (~86 MB, via Git LFS)
├── accident_frames/        ← Auto-saved accident frames
├── .streamlit/
│   └── config.toml         ← Dark theme + server settings
├── requirements.txt        ← Python dependencies
└── model.json              ← Keras model architecture reference
```

---

## 🙋 Author
**Vaibhav Rawat** — VisionRescue Accident Detection System
