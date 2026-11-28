"""Fine-tune an ImageNet-pretrained MobileNetV3-Large accident classifier.

The images in data/ are frames from ~30 CCTV clips (``test<clip>_<frame>.jpg``).
Frames of one clip are spread over data/train, data/val and data/test, so a
random split leaks near-identical frames and overstates accuracy. This script
pools every split and holds out whole clips instead.

    python train.py               # train with ~20% of clips held out, save best model
    python train.py --final       # then refit on every clip and save that model

Add your own labelled frames under data/<anything>/Accident and
data/<anything>/Non Accident (e.g. frames from dashcam or phone footage) and
re-run to make the model fit your cameras better.

Frames are fed at 400x224 (16:9) rather than squashed to a square, so small,
distant crashes in wide CCTV views keep enough pixels to be seen.

Runs on CPU: images are cached at 456x256 in RAM (~350 MB per 1000 images),
torch uses at most 8 threads and the process runs at below-normal priority,
so the machine stays usable while it trains.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2 as T

from detector import CLASSES, IMAGENET_MEAN, IMAGENET_STD, PROJECT_DIR, build_mobilenet

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CACHE_HW = (256, 456)   # (height, width) kept in RAM
INPUT_HW = (224, 400)   # (height, width) fed to the network, 16:9 like CCTV/dashcam
ACCIDENT = CLASSES.index("Accident")


def lower_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(10)


def clip_id(filename: str) -> str:
    """'test10_33.jpg' -> 'test10', 'acc1 (7).jpg' -> 'acc1', '5_23.jpg' -> '5'."""
    stem = Path(filename).stem
    m = re.match(r"^(.*?)[ _]*\(?\d+\)?$", stem)
    return m.group(1) if m and m.group(1) else stem


def collect(data_dir: Path):
    paths, labels, clips = [], [], []
    seen = {}
    for label, cls in enumerate(CLASSES):
        for d in sorted(p for p in data_dir.rglob(cls) if p.is_dir() and p.name == cls):
            for f in sorted(d.iterdir()):
                if f.suffix.lower() not in IMG_EXTS:
                    continue
                key = f.name
                if key in seen and seen[key] != label:
                    print(f"  ! {f.name} is labelled both ways, skipping the second copy")
                    continue
                seen[key] = label
                paths.append(f)
                labels.append(label)
                clips.append(clip_id(f.name))
    return paths, np.array(labels), np.array(clips)


def load_images(paths) -> np.ndarray:
    out = np.empty((len(paths), CACHE_HW[0], CACHE_HW[1], 3), np.uint8)
    for i, p in enumerate(paths):
        bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unreadable image: {p}")
        bgr = cv2.resize(bgr, (CACHE_HW[1], CACHE_HW[0]), interpolation=cv2.INTER_AREA)
        out[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return out


def pick_holdout(labels, clips, frac: float, seed: int) -> set[str]:
    """Hold out whole clips that contain both classes (realistic before/after footage)."""
    mixed = sorted(str(c) for c in set(clips) if len(set(labels[clips == c])) == 2)
    rng = random.Random(seed)
    rng.shuffle(mixed)
    n = max(2, round(frac * len(set(clips))))
    return set(mixed[:n])


TRAIN_TF = T.Compose([
    T.RandomResizedCrop(INPUT_HW, scale=(0.6, 1.0), ratio=(1.4, 2.2), antialias=True),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.05)], p=0.8),
    T.RandomGrayscale(p=0.1),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.25),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
EVAL_TF = T.Compose([
    T.Resize(INPUT_HW, antialias=True),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8


@torch.no_grad()
def predict(model, imgs: torch.Tensor, batch: int = 64) -> np.ndarray:
    """P(accident) with the same mirrored TTA the app uses."""
    model.eval()
    out = []
    for i in range(0, len(imgs), batch):
        x = EVAL_TF(imgs[i:i + batch])
        p = F.softmax(model(x), 1)[:, ACCIDENT] + F.softmax(model(torch.flip(x, [3])), 1)[:, ACCIDENT]
        out.append((p / 2).numpy())
    return np.concatenate(out)


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    pos, neg = score[y_true == 1], score[y_true == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(is_acc: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    pred = prob >= thr
    tp = int((pred & is_acc).sum()); fn = int((~pred & is_acc).sum())
    fp = int((pred & ~is_acc).sum()); tn = int((~pred & ~is_acc).sum())
    recall = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    return {"auc": roc_auc(is_acc.astype(int), prob), "acc": (tp + tn) / len(prob),
            "recall": recall, "specificity": spec, "balanced_acc": (recall + spec) / 2,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def best_threshold(is_acc: np.ndarray, prob: np.ndarray) -> float:
    """Youden's J on held-out clips, kept in a sane range."""
    grid = np.linspace(0.2, 0.85, 66)
    scores = [metrics(is_acc, prob, t)["balanced_acc"] for t in grid]
    return float(grid[int(np.argmax(scores))])


def train(imgs, labels, epochs, args, eval_set=None, stop_after=None, tag=""):
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    from torchvision.models import MobileNet_V3_Large_Weights

    model = build_mobilenet(len(CLASSES), weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    # Keep the generic low-level ImageNet filters fixed: with ~30 clips, tuning them
    # mostly memorises the training cameras instead of what a crash looks like.
    frozen = model.features[:args.freeze]
    for prm in frozen.parameters():
        prm.requires_grad_(False)
    opt = torch.optim.AdamW([
        {"params": [q for q in model.features.parameters() if q.requires_grad], "lr": args.lr * 0.1},
        {"params": model.classifier.parameters(), "lr": args.lr},
    ], weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(imgs) / args.batch)
    total = epochs * steps_per_epoch
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    counts = np.bincount(labels, minlength=len(CLASSES))
    weight = torch.tensor(len(labels) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
    y_all = torch.from_numpy(labels).long()

    best = {"auc": -1.0}
    for epoch in range(1, (stop_after or epochs) + 1):
        model.train()
        frozen.eval()  # frozen layers keep their ImageNet BatchNorm statistics
        t0, run_loss = time.time(), 0.0
        perm = torch.randperm(len(imgs))
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            x = torch.stack([TRAIN_TF(img) for img in imgs[idx]])
            loss = loss_fn(model(x), y_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run_loss += loss.item() * len(idx)
        msg = f"{tag}epoch {epoch:2d}/{stop_after or epochs}  loss {run_loss / len(imgs):.4f}  {time.time() - t0:5.1f}s"
        if eval_set is not None:
            e_imgs, e_labels = eval_set
            prob = predict(model, e_imgs)
            m = metrics(e_labels == ACCIDENT, prob, 0.5)
            msg += f"  | held-out AUC {m['auc']:.3f} bal-acc {m['balanced_acc']:.3f} recall {m['recall']:.3f} spec {m['specificity']:.3f}"
            if m["auc"] > best["auc"] + 1e-4:
                best = {"auc": m["auc"], "epoch": epoch, "prob": prob,
                        "state": {k: v.clone() for k, v in model.state_dict().items()}}
        print(msg, flush=True)

    if eval_set is not None:
        model.load_state_dict(best["state"])
    return model, best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(PROJECT_DIR / "data"))
    ap.add_argument("--out", default=str(PROJECT_DIR / "saved_models" / "accident_mobilenetv3.pth"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--freeze", type=int, default=7, help="number of early MobileNet blocks kept frozen")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.2, help="fraction of clips held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--final", action="store_true", help="refit on all clips after evaluation")
    args = ap.parse_args()

    lower_priority()
    torch.set_num_threads(args.threads)
    print(f"torch {torch.__version__}, {args.threads} threads, below-normal priority")

    paths, labels, clips = collect(Path(args.data))
    if not len(paths):
        raise SystemExit(f"No images under {args.data}/**/Accident or Non Accident")
    print(f"{len(paths)} images from {len(set(clips))} clips "
          f"({(labels == ACCIDENT).sum()} accident / {(labels != ACCIDENT).sum()} non-accident)")
    t0 = time.time()
    imgs = to_tensor(load_images(paths))
    print(f"cached images in {time.time() - t0:.1f}s ({imgs.numel() / 1e6:.0f} MB)")

    held = pick_holdout(labels, clips, args.holdout, args.seed)
    is_held = np.isin(clips, sorted(held))
    print(f"held-out clips ({is_held.sum()} frames): {', '.join(sorted(held))}")

    model, best = train(imgs[~is_held], labels[~is_held], args.epochs, args,
                        eval_set=(imgs[is_held], labels[is_held]))
    held_acc = labels[is_held] == ACCIDENT
    thr = best_threshold(held_acc, best["prob"])
    m = metrics(held_acc, best["prob"], thr)
    print(f"\nbest epoch {best['epoch']}  threshold {thr:.2f}  held-out: AUC {m['auc']:.3f}  "
          f"acc {m['acc']:.3f}  recall {m['recall']:.3f}  specificity {m['specificity']:.3f}  "
          f"(TP {m['tp']} FN {m['fn']} FP {m['fp']} TN {m['tn']})")

    trained_on = "train clips only"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(path, mdl, trained_on):
        torch.save({
            "arch": "mobilenet_v3_large",
            "state_dict": mdl.state_dict(),
            "classes": list(CLASSES),
            "input_size": list(INPUT_HW),
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "threshold": thr,
            "metrics": {k: float(v) for k, v in m.items()},
            "holdout_clips": sorted(held),
            "trained_on": trained_on,
        }, path)
        print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB, trained on {trained_on})")

    if args.final:
        # keep the held-out-only model too: it is the one the metrics above describe
        save(out.with_name(out.stem + ".holdout.pth"), model, trained_on)
        print(f"\nrefitting on all {len(set(clips))} clips for {best['epoch']} epochs ...")
        model, _ = train(imgs, labels, args.epochs, args, stop_after=best["epoch"], tag="[final] ")
        trained_on = "all clips"

    save(out, model, trained_on)


if __name__ == "__main__":
    main()
