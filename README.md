# 🚨 VisionRescue — Real-Time Accident Detection System

A road accident detection system that monitors video feeds (dashcam / CCTV / phone / drone)
and raises instant alerts when an accident is detected. Detection is done by **Qwen3.5**, a
vision-language model that runs **entirely on your own computer** (Intel OpenVINO on the
laptop's Iris Xe GPU): it looks at the scene and answers *"is a road accident visible?"*,
so it works on footage it was never trained on.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 Vision-Language Model | Qwen3.5-2B (INT8, OpenVINO) judges each analysed frame; runs offline on the iGPU/CPU |
| 🛡️ False-alarm guard | Every suspicious frame is double-checked with a second, stricter question; ambulances, police lights, jams and parked cars are rejected |
| 🔁 CNN fallback | The original MobileNetV3 / CNN classifier is still available (`DETECTOR=cnn`) |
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
python -m venv venv
venv\Scripts\activate          # Windows  (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

### 3. Download the model (once, ~2.7 GB)
```bash
python download_model.py
```
Fetches `OpenVINO/Qwen3.5-2B-int8-ov` (Intel's official OpenVINO build of Qwen3.5-2B,
Apache-2.0) into `models/qwen3.5-2b-int8-ov/`. After this nothing goes over the network:
the model is loaded from that folder and runs on your machine. The first start compiles it
for your GPU (~1 min); later starts reuse the compiled cache in `models/…/.ov_cache`.

### 4. Configure `.env`
```bash
copy .env.example .env         # cp on Linux/macOS
```
Fill in `SENDER_EMAIL`, `GMAIL_APP_PASSWORD` and `RECIPIENT_EMAIL`. Personal data lives
**only** in `.env` (git-ignored) — never in the code. Optional: `MODEL_PATH`.

### 5. (Optional) Train the fallback CNN
```bash
python train.py --final
```
Only needed for `DETECTOR=cnn`: fine-tunes MobileNetV3 on `data/` and saves
`saved_models/accident_mobilenetv3.pth`.

### 6. Run the App
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** 🎉

Check a single clip from the terminal (per-second scores and detected events):
```bash
python detector.py path\to\video.mp4
```

---

## ⚙️ Configuration (Sidebar)

| Setting | Default | Description |
|---------|---------|-------------|
| Detection Threshold | VLM 0.55 · CNN calibrated | Combined P(accident) a frame needs to raise an accident |
| Confirmation Window | VLM 0 s · CNN 1 s | VLM: 0 = one double-checked frame decides; 2 s also requires the next analysed frame (useful for 24/7 streams) |
| Alert Cooldown | 8 s | Min video time between repeated alerts |
| Analyse One Frame Every | 1 s (VLM) | Clips shorter than 8 s are always analysed every 0.25 s. ~2–5 s of computing per analysed frame on an Iris Xe GPU |
| Process Every Nth Frame | 2 (CNN only) | Skip frames for faster processing |
| Email Alerts | On if `.env` is complete | Sender/recipient prefilled from `.env`; the app password stays server-side |

### Email Setup (optional)
1. Enable 2FA on your Google account
2. Generate a [Gmail App Password](https://support.google.com/accounts/answer/185833)
3. Put it in `.env` as `GMAIL_APP_PASSWORD` (with `SENDER_EMAIL` and `RECIPIENT_EMAIL`)

---

## 🧠 Detection Pipeline

```
                                    ┌─ Q1 "is a road accident visible?"   P1 < 0.3 ──► normal frame
video ──► 1 frame/s (4/s for  ──► Qwen3.5-2B ┤
          clips < 8 s), 768 px      (local)  └─ Q2 strict re-check        P = √(P1·P2) ≥ 0.55 ──► accident event ──► alert + e-mail
```

1. **Frame sampling** (`detector.FrameSampler`, `detector.sample_period`) — one frame per
   second of *video time*, four per second for clips shorter than 8 s (in a short CCTV
   clip the collision may be on screen for a quarter of a second). Any resolution and frame rate; 4K frames are
   only decoded when analysed.
2. **Question 1 — screen** (`vlm_detector.ACCIDENT_PROMPT`). The frame, resized to 768 px on
   its long side, is shown to **Qwen3.5-2B** with a precise question: is a collision, a
   vehicle hitting a person/object/barrier, or a crashed / overturned / burning / badly
   damaged vehicle visible — while normal traffic, jams, parked cars and emergency vehicles
   *without* a crash do not count. The probability of the one-token answer "Yes" is P1.
   Most normal frames stop here (P1 < 0.3).
3. **Question 2 — strict re-check** (`vlm_detector.CONFIRM_PROMPT`). Suspicious frames are
   asked a second, differently worded question that is strict about look-alikes
   (ambulances, police and fire crews, jams, road works). The frame's score is the
   geometric mean √(P1·P2), so **both answers must agree**: in the night-time ambulance
   video, question 1 was fooled by the flashing lights (up to 0.73) but question 2 never
   went above 0.12, so no frame scored more than 0.30.
4. **Event rule** (`detector.EventTracker`, settings in `detector.VLM_EVENT_DEFAULTS`) — a
   frame scoring ≥ 0.55 opens an accident *event*; each crash is alerted once (cooldown)
   and saved to `accident_frames/`.

The model was pre-trained on billions of image-text pairs, so it recognises crashes in
CCTV, dashcam, drone, phone and motorsport footage without being trained on any of it.
P(accident) for each analysed frame is shown live and as a chart at the end.

**Runs locally.** Weights: `models/qwen3.5-2b-int8-ov/` (Intel's INT8 OpenVINO build,
2.7 GB). Inference: OpenVINO GenAI on the Intel Iris Xe iGPU (~2.2 s per question: one
question for a normal frame, two for a suspicious one), or the CPU when no GPU is
available. No API, no internet connection needed after the download.

**Why not the CNN?** The original classifiers were trained on frames from ~30 CCTV clips.
On new footage they mostly react to the camera style, not to the crash — see the benchmark.
They remain available as a fallback (`DETECTOR=cnn` in `.env`, `train.py`).

## 📊 Accuracy

Measured on **90 labelled videos that no model here was trained on** — 39 with a crash,
51 without — and scored per video: *accident* if at least one accident event is raised.

| Source | Videos | What it tests |
|--------|--------|---------------|
| Our own test clips | 5 | night ambulance scene (no crash), aerial truck crash, race-track crash, normal traffic, CCTV crash compilation |
| Nexar dashcam ([HF](https://huggingface.co/datasets/luuuulinnnn/nexar-collision-prediction)) | 30 | normal driving: day, night, rain, heavy traffic |
| Accident-Videos ([HF](https://huggingface.co/datasets/pavitemple/Accident-Videos)) | 45 | CCTV: front, rear-end, pedestrian and object collisions + normal traffic |
| UniData car-accident sample ([HF](https://huggingface.co/datasets/ud-smart-city/car-accident-video)) | 10 | short CCTV crashes, several at night or far away |

| Detector (same 90 videos) | Accuracy | Crashes caught | Normal videos falsely flagged |
|--------------------------------|---------:|---------------:|------------------------------:|
| Original CNN (`accident_model.pth`)¹ | 64 % | 11 / 39 | 4 / 51 |
| MobileNetV3 retrained on `data/`¹ | 69 % | 12 / 39 | 1 / 51 |
| Qwen3.5-2B, one question, 448 px | 81 % | 28 / 39 | 6 / 51 |
| Qwen3.5-2B, one question, 768 px | 88 % | 30 / 39 | 2 / 51 |
| **Qwen3.5-2B, two questions, 768 px (shipped)**² | **87 %** | **27 / 39** | **0 / 51** |

¹ at the threshold that suited it best on this benchmark — its most favourable setting.
² measured through the app's own code (`detector.load_detector` → the app's frame
sampling → the event rule), exactly as an uploaded video is processed. The other rows
were scored offline on the same videos with slightly different frame timing.

**All 5 of our own test clips are classified correctly**, with a wide margin: the two
normal clips peak at 0.30 (ambulance) and 0.29, the three crashes at 0.86–0.97, and the
race-track crash is flagged at 2.0 s (the crash happens at 1.4–4 s). Over all 51 normal
videos no frame reached the 0.55 alert line (highest 0.48).

### Held-out check on a new kind of footage

After all settings above were fixed, the shipped detector was run on 50 clips from a
dataset it had never been tuned on — motorcycle **helmet-camera** crashes and normal
rides ([smart-dashcam](https://huggingface.co/datasets/smart-dashcam/motorcycle-accident-driving-datasets)):

| | Crashes caught | Normal rides falsely flagged |
|--|--:|--:|
| 25 crash + 25 normal clips | 9 / 25 | **0 / 25** |

(measured with 0.5 s sampling, before short clips were switched to 0.25 s.)

**In total: 140 videos, 0 of 76 normal videos falsely flagged.**

**What it misses.** Most missed crashes are CCTV clips where the collision is a few pixels
wide (far away or at night) and lasts a fraction of a second — four of the UniData clips
never score above 0.11, because no single frame shows a crash. The detector judges still
frames, so it needs the crash or its aftermath (wreck, debris, a fallen rider) to be
visible in at least one analysed frame. For the same reason, crashes filmed *by a camera
on the crashing vehicle itself* (helmet cameras) are the weakest case (9 of 25 above): the
frame shows the road or sky tumbling rather than a crash scene. Reworded questions and an
extra "first-person crash" question were tried; the extra question raised false alarms on
ordinary dashcam driving, so it was not shipped — the detector is tuned to stay quiet on
normal footage rather than to guess.

Measure it on your own clips (same sampling and rule as the app):
```bash
python evaluate.py D:\my_clips      # expects my_clips\accident\*.mp4 and my_clips\normal\*.mp4
```

Run the tests with `python -m unittest discover -s tests -v`
(add `RUN_VLM_TESTS=1` to also load the real model).

---

## 📁 Project Structure

```
VisionRescue/
├── app.py                  ← Enhanced Streamlit app (premium UI)
├── accident.py             ← Minimal app (same detector)
├── detector.py             ← Model selection, CNN classifier, frame sampling, event logic, CLI
├── vlm_detector.py         ← Qwen3.5 vision-language judge (OpenVINO, runs locally)
├── download_model.py       ← One-time download of the VLM into models/
├── evaluate.py             ← Accuracy on your own labelled videos (eval_videos/)
├── train.py                ← Fine-tunes the fallback MobileNetV3 on data/
├── extract_frames.py       ← Turns your videos into labelled training frames
├── tests/                  ← Unit tests (python -m unittest discover -s tests)
├── .env.example            ← Template for .env (personal settings, git-ignored)
├── models/
│   └── qwen3.5-2b-int8-ov/ ← VLM weights (download_model.py, git-ignored)
├── saved_models/
│   ├── accident_mobilenetv3.pth ← Fallback CNN from train.py
│   └── accident_model.pth  ← Original CNN weights (~86 MB, via Git LFS)
├── accident_frames/        ← Auto-saved accident frames
├── .streamlit/
│   └── config.toml         ← Dark theme + server settings
├── requirements.txt        ← Python dependencies
└── model.json              ← Keras model architecture reference
```

---

## 🙋 Author
**Vaibhav Rawat** — VisionRescue Accident Detection System
