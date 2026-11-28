"""Measure the detector on your own labelled videos (the numbers for a report).

Put clips in two folders and run:

    eval_videos/accident/*.mp4     every clip that shows a crash somewhere
    eval_videos/normal/*.mp4       clips with no crash (traffic, ambulances, night, rain...)

    python evaluate.py                         # default folder eval_videos/
    python evaluate.py D:/my_clips --detector cnn

Each clip goes through exactly the same pipeline as the app (same frame
sampling, same event rule) and gets one verdict: ACCIDENT if at least one
accident event is raised, otherwise NORMAL. Per-frame scores are saved to
<folder>/scores_<model>.json so thresholds can be compared without re-running.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from detector import (
    PROJECT_DIR, EventTracker, FrameSampler, event_config_for, load_detector, load_env, sample_period,
)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


def score_video(model, path: Path, every: int) -> tuple[list[tuple[float, float]], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:
        fps = 25.0
    duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    sampler = FrameSampler(sample_period(model, duration), every)
    scores, idx = [], 0
    while cap.grab():
        t = idx / fps
        idx += 1
        if sampler.take(t):
            ok, frame = cap.retrieve()
            if ok:
                scores.append((round(t, 3), float(model.predict(frame))))
    cap.release()
    return scores, idx / fps


def verdict(scores, cfg) -> list[float]:
    tracker = EventTracker(cfg)
    return [t for t, p in scores if tracker.update(t, p).event_started]


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description="Accuracy of the detector on labelled videos.")
    ap.add_argument("folder", nargs="?", default=str(PROJECT_DIR / "eval_videos"))
    ap.add_argument("--detector", choices=("vlm", "cnn"), default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--every", type=int, default=2, help="CNN: score every Nth frame")
    args = ap.parse_args()

    root = Path(args.folder)
    clips = [(p, 1) for p in sorted((root / "accident").glob("*")) if p.suffix.lower() in VIDEO_EXTS]
    clips += [(p, 0) for p in sorted((root / "normal").glob("*")) if p.suffix.lower() in VIDEO_EXTS]
    if not clips:
        raise SystemExit(f"No videos in {root}/accident or {root}/normal")

    model = load_detector(args.detector)
    if model is None:
        raise SystemExit("No model found. Run `python download_model.py` or `python train.py`.")
    cfg = event_config_for(model, threshold=args.threshold)
    tag = getattr(model, "score_tag", model.info.arch).replace(".", "")
    cache_file = root / f"scores_{tag}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    print(f"model: {model.info.name or model.info.arch}   threshold {cfg.threshold:.2f}   {len(clips)} clips\n")

    tp = fp = tn = fn = 0
    t0 = time.time()
    for path, label in clips:
        key = f"{path.parent.name}/{path.name}"
        if key not in cache:
            scores, dur = score_video(model, path, args.every)
            cache[key] = {"scores": scores, "dur": dur}
            cache_file.write_text(json.dumps(cache))
        scores = [tuple(x) for x in cache[key]["scores"]]
        events = verdict(scores, cfg)
        pred = 1 if events else 0
        tp += pred and label
        fp += pred and not label
        tn += (not pred) and (not label)
        fn += (not pred) and label
        mark = "ok " if pred == label else "XX "
        when = f" first at {events[0]:.1f}s" if events else ""
        peak = max((p for _, p in scores), default=0.0)
        print(f"{mark}{'accident' if label else 'normal  '} -> {'ACCIDENT' if pred else 'NORMAL  '}"
              f"  peak {peak:.2f}{when}   {key}")

    n = tp + fp + tn + fn
    print(f"\naccuracy {(tp + tn) / n:.1%}  ({tp + tn}/{n})")
    print(f"accident clips caught (recall): {tp}/{tp + fn}")
    print(f"normal clips falsely flagged:   {fp}/{fp + tn}")
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
