"""Turn your own videos into labelled training frames for train.py.

Give the time range(s) in which the accident is visible (crash and aftermath);
every other sampled frame is stored as "Non Accident":

    python extract_frames.py crash.mp4 --accident 4.5-12
    python extract_frames.py clip.mp4 --accident 3-6 --accident 20-25 --fps 2
    python extract_frames.py normal_traffic.mp4            # no accident in it

Frames go to data/custom/Accident and data/custom/Non Accident, named
<video>_<frame>.jpg so train.py keeps each video on one side of its split.
Then retrain:  python train.py --final
"""
import argparse
import re
from pathlib import Path

import cv2

from detector import PROJECT_DIR


def parse_range(text: str) -> tuple[float, float]:
    m = re.fullmatch(r"\s*([\d.]+)\s*-\s*([\d.]+)\s*", text)
    if not m or float(m.group(1)) > float(m.group(2)):
        raise argparse.ArgumentTypeError(f"expected START-END in seconds, got {text!r}")
    return float(m.group(1)), float(m.group(2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--accident", type=parse_range, action="append", default=[],
                    metavar="START-END", help="seconds where the accident is visible (repeatable)")
    ap.add_argument("--fps", type=float, default=2.0, help="frames to keep per second of video")
    ap.add_argument("--out", default=str(PROJECT_DIR / "data" / "custom"))
    ap.add_argument("--margin", type=float, default=0.5,
                    help="skip frames this close to a range edge (ambiguous labels)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / args.fps))
    # <stem>_<frame>.jpg: train.py's clip_id() maps every frame back to <stem>
    stem = re.sub(r"[^\w-]+", "-", Path(args.video).stem).strip("-") or "video"
    out = Path(args.out)
    for cls in ("Accident", "Non Accident"):
        (out / cls).mkdir(parents=True, exist_ok=True)

    counts = {"Accident": 0, "Non Accident": 0, "skipped": 0}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t = idx / fps
            near_edge = any(abs(t - s) < args.margin or abs(t - e) < args.margin for s, e in args.accident)
            if near_edge:
                counts["skipped"] += 1
            else:
                cls = "Accident" if any(s <= t <= e for s, e in args.accident) else "Non Accident"
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                buf.tofile(str(out / cls / f"{stem}_{idx}.jpg"))
                counts[cls] += 1
        idx += 1
    cap.release()
    print(f"{args.video}: {counts['Accident']} accident, {counts['Non Accident']} non-accident frames "
          f"written to {out} ({counts['skipped']} skipped near range edges)")


if __name__ == "__main__":
    main()
