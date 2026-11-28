"""VisionRescue detection core: model loading, frame scoring and event logic.

Kept free of Streamlit so the same code runs in the app, in training and from
the command line:

    python detector.py path/to/video.mp4            # per-second scores + events
    python detector.py clip.mp4 --threshold 0.6 --every 2
"""
from __future__ import annotations

import argparse
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).resolve().parent

# Folder names in data/, sorted alphabetically (the order Keras / ImageFolder
# assign class indices). Index 0 is "Accident" for both model formats.
CLASSES = ("Accident", "Non Accident")
ACCIDENT_INDEX = 0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Preferred first: the fine-tuned MobileNetV3 produced by train.py.
DEFAULT_MODEL_CANDIDATES = (
    "saved_models/accident_mobilenetv3.pth",
    "saved_models/accident_model.pth",
)


def load_env() -> None:
    """Load PROJECT_DIR/.env into os.environ (real environment variables win)."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv missing: fall back to the real environment
        return
    load_dotenv(PROJECT_DIR / ".env", override=False)


def resolve_model_path(explicit: str | None = None) -> Path | None:
    """MODEL_PATH from the environment wins, then the newest bundled model."""
    candidate = explicit or os.getenv("MODEL_PATH", "").strip()
    if candidate:
        p = Path(candidate)
        return p if p.is_absolute() else PROJECT_DIR / p
    for rel in DEFAULT_MODEL_CANDIDATES:
        p = PROJECT_DIR / rel
        if p.exists():
            return p
    return None


# ─────────────────────────────────────────────
# Model architectures
# ─────────────────────────────────────────────
class LegacyAccidentCNN(nn.Module):
    """4-layer CNN from the original repo (saved_models/accident_model.pth)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 13 * 13, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_mobilenet(num_classes: int = 2, weights=None) -> nn.Module:
    from torchvision.models import mobilenet_v3_large

    model = mobilenet_v3_large(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


@dataclass(frozen=True)
class ModelInfo:
    arch: str
    input_hw: tuple           # (height, width) the network expects
    mean: tuple
    std: tuple
    accident_index: int
    threshold: float          # recommended P(accident) cut-off for this model
    metrics: dict
    name: str = ""            # human-readable model name for the UI
    sample_sec: float = 0.0   # analyse one frame per this many video seconds (0 = use frame skip)


class AccidentClassifier:
    """Scores single BGR frames (as read by OpenCV) with P(accident)."""

    def __init__(self, path: str | Path, tta: bool | None = None, device: str = "cpu"):
        """tta=None: mirrored test-time augmentation only for models trained with flips
        (it lowers the legacy CNN's accuracy, which never saw mirrored images)."""
        self.device = torch.device(device)
        ckpt = torch.load(path, map_location=self.device, weights_only=True)

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            if ckpt.get("arch") != "mobilenet_v3_large":
                raise ValueError(f"Unsupported model architecture: {ckpt.get('arch')!r}")
            classes = list(ckpt["classes"])
            model = build_mobilenet(len(classes))
            model.load_state_dict(ckpt["state_dict"])
            size = ckpt["input_size"]
            self.info = ModelInfo(
                arch="mobilenet_v3_large",
                input_hw=(int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1])),
                mean=tuple(ckpt["mean"]),
                std=tuple(ckpt["std"]),
                accident_index=classes.index("Accident"),
                threshold=float(ckpt.get("threshold", 0.5)),
                metrics=dict(ckpt.get("metrics", {})),
            )
        else:  # original repo checkpoint: a bare state_dict for LegacyAccidentCNN
            model = LegacyAccidentCNN()
            model.load_state_dict(ckpt)
            self.info = ModelInfo(
                arch="legacy_cnn", input_hw=(250, 250), mean=(0.5,) * 3, std=(0.5,) * 3,
                accident_index=ACCIDENT_INDEX, threshold=0.5, metrics={},
            )

        self.tta = (self.info.arch != "legacy_cnn") if tta is None else tta
        self.model = model.to(self.device).eval()
        self._mean = np.asarray(self.info.mean, np.float32)
        self._std = np.asarray(self.info.std, np.float32)

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = self.info.input_hw
        img = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self._mean) / self._std
        return np.transpose(img, (2, 0, 1))

    @torch.no_grad()
    def predict_batch(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        """P(accident) for each frame; averages with a mirrored copy when tta=True."""
        x = torch.from_numpy(np.stack([self.preprocess(f) for f in frames_bgr])).to(self.device)
        probs = F.softmax(self.model(x), dim=1)[:, self.info.accident_index]
        if self.tta:
            flipped = F.softmax(self.model(torch.flip(x, dims=[3])), dim=1)[:, self.info.accident_index]
            probs = (probs + flipped) / 2
        return probs.cpu().numpy()

    def predict(self, frame_bgr: np.ndarray) -> float:
        return float(self.predict_batch([frame_bgr])[0])


# Event settings for the vision-language model (vlm_detector.py), chosen on a
# 90-video benchmark (dashcam, CCTV, drone, night, race track) and then checked on
# a held-out set the settings were not tuned on (see README, "Accuracy").
# Each frame is already confirmed inside the model (two questions must agree), so
# one analysed frame over the threshold raises the event: many real crashes are
# on screen for only a second or two, and waiting for a second frame missed them.
VLM_EVENT_DEFAULTS = {
    "threshold": 0.55,     # combined P(accident) of a frame (normal videos peaked at 0.48, crashes 0.58+)
    "sample_sec": 1.0,     # analyse one frame per second of video ...
    "window_sec": 0.0,     # ... and decide on that frame alone
    "min_hit_ratio": 1.0,
    "min_frames": 1,
}
# Clips shorter than this are analysed four times per second: in a 2-second CCTV
# clip the collision may be visible for a quarter of a second. On the benchmark,
# 0.25 s instead of 0.5 s caught 29 instead of 25 of 39 crashes, with no new false
# alarms; longer videos gained nothing from denser sampling.
SHORT_CLIP_SEC = 8.0
SHORT_CLIP_SAMPLE_SEC = 0.25


def sample_period(model, duration_sec: float | None = None, requested: float | None = None) -> float:
    """Seconds of video between analysed frames (0 = use the CNN's every-Nth-frame skip).

    VLM: ``requested`` (or the model's default, 1 s) for long videos and live streams,
    at most SHORT_CLIP_SAMPLE_SEC for files shorter than SHORT_CLIP_SEC.
    """
    base = float(requested or model.info.sample_sec or 0.0)
    if base <= 0:
        return 0.0
    if duration_sec and 0 < duration_sec < SHORT_CLIP_SEC:
        return min(base, SHORT_CLIP_SAMPLE_SEC)
    return base


def load_detector(prefer: str | None = None):
    """The best available model: the local VLM, else the CNN classifier.

    prefer / DETECTOR in .env: "vlm" or "cnn" (default: vlm when installed).
    Returns None when no model is available at all.
    """
    prefer = (prefer or os.getenv("DETECTOR", "") or "vlm").strip().lower()
    if prefer == "vlm":
        from vlm_detector import VLMAccidentJudge, vlm_available

        if vlm_available():
            return VLMAccidentJudge()
    path = resolve_model_path()
    if path is not None and path.exists():
        return AccidentClassifier(path)
    return None


def event_config_for(model, **overrides) -> "EventConfig":
    """Event settings matched to the model type (VLM votes come once per second)."""
    overrides = {k: v for k, v in overrides.items() if v is not None}
    is_vlm = getattr(model, "info", None) is not None and model.info.arch == "qwen3.5-vlm"
    if is_vlm:
        base = {k: v for k, v in VLM_EVENT_DEFAULTS.items() if k != "sample_sec"}
    else:
        base = {"threshold": model.info.threshold if model is not None else 0.5}
    base.update(overrides)
    if is_vlm and base["window_sec"] > 0 and "min_frames" not in overrides:
        base["min_frames"] = 2  # a confirmation window means "the next frame must agree too"
    return EventConfig(**base)


# ─────────────────────────────────────────────
# Temporal event logic
# ─────────────────────────────────────────────
@dataclass
class EventConfig:
    threshold: float = 0.5        # P(accident) a frame needs to count as a "hit"
    window_sec: float = 1.0       # look-back window for the vote
    min_hit_ratio: float = 0.6    # share of hits in the window needed to raise an event
    min_frames: int = 3           # never decide on fewer scored frames than this
    release_sec: float = 3.0      # event ends after this long without a majority of hits
    cooldown_sec: float = 8.0     # minimum video time between two alerts


@dataclass
class FrameDecision:
    prob: float                   # this frame's P(accident)
    smoothed_prob: float          # mean P(accident) over the window
    hit_ratio: float              # share of window frames >= threshold
    in_event: bool                # an accident event is ongoing
    event_started: bool           # this frame opened a new event
    alert: bool                   # event_started and outside the cooldown


class EventTracker:
    """Turns noisy per-frame probabilities into discrete accident events.

    One confident frame is not enough: an event opens only when at least
    ``min_hit_ratio`` of the frames scored in the last ``window_sec`` seconds
    (and at least ``min_frames`` of them) reach ``threshold``. That suppresses
    single-frame false alarms without averaging away a short, clear crash the
    way a plain moving average of probabilities does. The event stays open
    until the vote has been below half that ratio for ``release_sec``, so one
    crash is counted once rather than once per frame.

    Times are in *video* seconds, so behaviour is the same whether a file is
    processed faster or slower than real time, and whatever frame skip is used.
    """

    def __init__(self, config: EventConfig):
        self.cfg = config
        self.reset()

    def reset(self) -> None:
        self._window: deque[tuple[float, float]] = deque()
        self.in_event = False
        self._last_support_t = -float("inf")
        self._last_alert_t = -float("inf")
        self.event_count = 0

    def update(self, t: float, prob: float) -> FrameDecision:
        cfg = self.cfg
        self._window.append((t, prob))
        while len(self._window) > cfg.min_frames and self._window[0][0] <= t - cfg.window_sec:
            self._window.popleft()

        probs = [p for _, p in self._window]
        hit_ratio = sum(p >= cfg.threshold for p in probs) / len(probs)
        smoothed = float(np.mean(probs))
        enough = len(probs) >= cfg.min_frames

        started = False
        if enough and hit_ratio >= cfg.min_hit_ratio:
            self._last_support_t = t
            if not self.in_event:
                self.in_event = True
                started = True
                self.event_count += 1
        elif self.in_event:
            if hit_ratio >= cfg.min_hit_ratio / 2:
                self._last_support_t = t
            elif t - self._last_support_t >= cfg.release_sec:
                self.in_event = False

        alert = started and (t - self._last_alert_t) >= cfg.cooldown_sec
        if alert:
            self._last_alert_t = t
        return FrameDecision(prob, smoothed, hit_ratio, self.in_event, started, alert)


# ─────────────────────────────────────────────
# Command-line check for a single video
# ─────────────────────────────────────────────
class FrameSampler:
    """Picks which decoded frames get analysed.

    sample_sec > 0: one frame per ``sample_sec`` of video time (the VLM's pace);
    otherwise every ``every``-th frame (the fast CNN).
    """

    def __init__(self, sample_sec: float = 0.0, every: int = 1):
        self.sample_sec = float(sample_sec)
        self.every = max(1, int(every))
        self._next_t = -float("inf")
        self._count = -1

    def take(self, t: float) -> bool:
        self._count += 1
        if self.sample_sec > 0:
            if t + 1e-6 >= self._next_t:
                self._next_t = t + self.sample_sec
                return True
            return False
        return self._count % self.every == 0


def _main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description="Score a video and list detected accident events.")
    ap.add_argument("video")
    ap.add_argument("--detector", choices=("vlm", "cnn"), default=None,
                    help="vlm = local Qwen3.5 vision-language model (default when installed), cnn = trained classifier")
    ap.add_argument("--model", default=None, help="CNN checkpoint path (implies --detector cnn)")
    ap.add_argument("--threshold", type=float, default=None, help="default: the model's calibrated value")
    ap.add_argument("--every", type=int, default=2, help="CNN: score every Nth frame")
    ap.add_argument("--sample-sec", type=float, default=None, help="VLM: seconds between analysed frames")
    ap.add_argument("--no-tta", action="store_true", help="CNN: disable mirrored test-time augmentation")
    args = ap.parse_args()

    if args.model or args.detector == "cnn":
        path = resolve_model_path(args.model)
        if path is None or not path.exists():
            raise SystemExit("No CNN model found. Train one with `python train.py` or set MODEL_PATH in .env.")
        model = AccidentClassifier(path, tta=False if args.no_tta else None)
    else:
        model = load_detector(args.detector)
        if model is None:
            raise SystemExit("No model found. Run `python download_model.py` (VLM) or `python train.py` (CNN).")
    cfg = event_config_for(model, threshold=args.threshold)
    tracker = EventTracker(cfg)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:
        fps = 25.0
    duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    sample_sec = sample_period(model, duration, args.sample_sec)
    sampler = FrameSampler(sample_sec, args.every)
    print(f"model={model.info.name or model.info.arch}  threshold={cfg.threshold:.2f}  fps={fps:.1f}"
          + (f"  one frame per {sample_sec:g}s" if sample_sec else f"  every {args.every} frames"))

    idx, per_sec = 0, {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if sampler.take(t):
            d = tracker.update(t, model.predict(frame))
            per_sec.setdefault(int(t), []).append(d.prob)
            if d.event_started:
                print(f"  >> accident event #{tracker.event_count} at {t:6.2f}s (window mean {d.smoothed_prob:.2f})")
        idx += 1
    cap.release()

    print("\nsecond  max   mean  bar")
    for s, ps in sorted(per_sec.items()):
        print(f"{s:6d}  {max(ps):.2f}  {np.mean(ps):.2f}  {'#' * int(round(max(ps) * 20))}")
    verdict = "ACCIDENT" if tracker.event_count else "NO ACCIDENT"
    print(f"\n{verdict}: {tracker.event_count} accident event(s) in {idx / fps:.1f}s of video")


if __name__ == "__main__":
    _main()
