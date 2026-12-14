"""Robot-only training set from robot_fill.py's boxes, for fine-tuning the
detector on a broadcast it misses robots in (~2.5 of 6 a frame on Einstein).

Only frames where all six robots have a box (named, or tracked with match
score >= min_score) are used: a frame with a robot unboxed would teach the
detector that robot is background. Train on the first `split` of each match,
validate on the rest, so the check is on frames the model never saw.

python robot_dataset.py out_dir split step cfg.json:video.mp4:fill.npy ...
Labels keep the scouting model's class ids (1 robot_blue, 2 robot_red).
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
TOP = 690
out, split, step = Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
min_score = 0.7
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (out / sub).mkdir(parents=True, exist_ok=True)
for arg in sys.argv[4:]:
    cfgp, video, fillp = arg.split(":")
    cfg = json.load(open(cfgp)); tag = Path(cfgp).stem
    roster = {t: a for a, ts in cfg["roster"].items() for t in ts}
    F = np.load(fillp); F = F[(F[:, 6] == 1) | (F[:, 7] >= min_score)]
    by = defaultdict(list)
    for f, tm, x1, y1, x2, y2, src, sc in F:
        by[int(f)].append((int(tm), x1, y1, x2, y2))
    n = int(F[:, 0].max()) + 1
    good = sorted(f for f, v in by.items() if len({t for t, *_ in v}) == 6)
    want = {}
    for part, fs in (("train", [f for f in good if f < split * n]), ("val", [f for f in good if f >= split * n])):
        for f in fs[::step]:
            want[f] = part
    cap = cv2.VideoCapture(video); f = -1; k = Counter = 0
    while cap.grab():
        f += 1
        if f not in want:
            continue
        img = cap.retrieve()[1][:TOP]; H, W = img.shape[:2]
        name = f"{tag}_{f:06d}"
        cv2.imwrite(str(out / "images" / want[f] / f"{name}.jpg"), img)
        with open(out / "labels" / want[f] / f"{name}.txt", "w") as fh:
            for tm, x1, y1, x2, y2 in by[f]:
                x1, x2 = max(0, x1), min(W, x2); y1, y2 = max(0, y1), min(H, y2)
                c = 1 if roster[tm] == "blue" else 2
                fh.write(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
    print(tag, {p: sum(1 for v in want.values() if v == p) for p in ("train", "val")})
(out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: fuel\n  1: robot_blue\n  2: robot_red\n")
