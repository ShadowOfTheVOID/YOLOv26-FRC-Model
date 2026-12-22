"""Follow each named robot through the frames the detector lost it.

The detector finds ~2.5 of 6 robots a frame on Einstein broadcasts and each
robot is named in 24-52% of frames; most shots with no shooter started where
no robot was found. Between two namings of a team (every 3rd frame, from
attribute.appearance_names), track the robot by template matching from both
ends, half-resolution grey, search window around the last box, stopping when
the match falls below `min_score`. Held-out check: every 10th naming is hidden
and the tracker must land on it.

python robot_fill.py cfg.json video.mp4 out.npy
out rows: frame, team, x1, y1, x2, y2, source (1 named, 2 tracked), score
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import attribute as A

S = 0.5            # working scale
TOP = A.TOP_Y


def load_frames(video):
    cap = cv2.VideoCapture(video); out = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(im[:TOP], cv2.COLOR_BGR2GRAY)
        out.append(cv2.resize(g, None, fx=S, fy=S, interpolation=cv2.INTER_AREA))
    return out


def track(frames, f0, box, f1, step, min_score):
    """Follow box (full-res) from frame f0 toward f1 (exclusive). -> {f: (box, score)}"""
    x1, y1, x2, y2 = [v * S for v in box]
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 8:
        return {}
    tpl = frames[f0][int(y1):int(y2), int(x1):int(x2)].astype(np.float32)
    got = {}
    f = f0 + step
    while f != f1 and 0 <= f < len(frames):
        img = frames[f]
        mx, my = 0.5 * w + 4, 0.5 * h + 4
        sx1, sy1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        sx2, sy2 = int(min(img.shape[1], x2 + mx)), int(min(img.shape[0], y2 + my))
        win = img[sy1:sy2, sx1:sx2].astype(np.float32)
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            break
        r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, sc, _, (px, py) = cv2.minMaxLoc(r)
        if sc < min_score:
            break
        x1, y1 = sx1 + px, sy1 + py; x2, y2 = x1 + tpl.shape[1], y1 + tpl.shape[0]
        got[f] = ((x1 / S, y1 / S, x2 / S, y2 / S), sc)
        # adapt slowly so the template follows turning robots without drifting
        cur = img[int(y1):int(y2), int(x1):int(x2)].astype(np.float32)
        if cur.shape == tpl.shape:
            tpl = 0.9 * tpl + 0.1 * cur
        f += step
    return got


def fill(named, frames, max_gap, min_score):
    """named: {team: [(f, box)]} sorted. -> {team: {f: (box, src, score)}}"""
    out = {}
    for tm, seq in named.items():
        d = {f: (b, 1, 1.0) for f, b in seq}
        bounds = [(-1, None)] + seq + [(len(frames), None)]
        for (fa, ba), (fb, bb) in zip(bounds, bounds[1:]):
            if fb - fa <= 1:
                continue
            fwd = track(frames, fa, ba, min(fb, fa + max_gap), 1, min_score) if ba else {}
            bwd = track(frames, fb, bb, max(fa, fb - max_gap), -1, min_score) if bb else {}
            for f in set(fwd) | set(bwd):
                c = [x for x in (fwd.get(f), bwd.get(f)) if x]
                b, sc = max(c, key=lambda x: x[1])
                d[f] = (b, 2, sc)
        out[tm] = d
    return out


def confirm(full, dets, near_f=15, thr=0.3):
    """Keep a tracked box only where the DETECTOR saw a robot there too (any
    class, conf >= 0.1, IoU >= thr, within near_f frames). Without this the
    template tracker drifted onto floor, a referees' monitor stand, a person
    and a ramp once the robot left (seen in E1's held-out frames), and those
    boxes took shots -- why filling the gaps made attribution worse."""
    by = {}
    for r in dets:
        by.setdefault(int(r[0]), []).append(r[1:5])
    for tm, d in full.items():
        for f in [f for f, (b, src, sc) in d.items() if src == 2]:
            b = d[f][0]
            ok = any(iou(b, q) >= thr for g in range(f - near_f, f + near_f + 1) for q in by.get(g, ()))
            if not ok:
                del d[f]
    return full


def dedupe(full, thr=0.3):
    """Two robots cannot stand in one place. A tracker that slid onto a
    neighbour stayed there (E1 11-22 s: 5940's and 7407's boxes stacked on
    9470, so 9470's shots went partly to 5940). Per frame, a box overlapping
    a better one (named beats tracked, then match score) is dropped."""
    frames = {}
    for tm, d in full.items():
        for f, (b, src, sc) in d.items():
            frames.setdefault(f, []).append((src == 1, sc, tm, b))
    for f, xs in frames.items():
        xs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        kept = []
        for named, sc, tm, b in xs:
            if any(iou(b, k) > thr for k in kept):
                if not named:
                    del full[tm][f]
                continue
            kept.append(b)
    return full


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 0


def main():
    cfg = json.load(open(sys.argv[1])); video, out = sys.argv[2], sys.argv[3]
    max_gap = int(cfg.get("fill_gap_s", 20) * cfg["fps"]); min_score = cfg.get("fill_min_score", 0.5)
    roster = {int(t): a for a, ts in cfg["roster"].items() for t in ts}
    reads = defaultdict(list)
    for f, x1, y1, x2, y2, text, sc in json.load(open(cfg["ocr"])):
        t = A.to_team(text, roster)
        if t is not None:
            reads[int(f)].append(((x1, y1, x2, y2), t, sc))
    if cfg.get("smooth", True):
        from smooth_names import names
        ident = names(cfg)
    else:
        ident = A.appearance_names(cfg, roster, reads, gap_s=0, fps=cfg["fps"], hold=False)
    named = defaultdict(list)
    for f in sorted(ident):
        for tm, b in ident[f].items():
            named[tm].append((f, b))
    frames = load_frames(video)
    print("frames", len(frames), flush=True)
    # held-out check: hide every 10th naming, track, see where it lands
    hid = {tm: seq[5::10] for tm, seq in named.items()}
    kept = {tm: [x for i, x in enumerate(seq) if (i - 5) % 10] for tm, seq in named.items()}
    D0 = np.load(cfg["dets"]); D0 = D0[(D0[:, 6] > 0) & ((D0[:, 2] + D0[:, 4]) / 2 < TOP)]
    test = dedupe(confirm(fill(kept, frames, max_gap, min_score), D0))
    hit = tot = cov = 0
    for tm, xs in hid.items():
        for f, b in xs:
            tot += 1
            if f in test[tm] and test[tm][f][1] == 2:
                cov += 1; hit += iou(test[tm][f][0], b) >= 0.3
    print(f"held out: covered {cov}/{tot}, on the robot (IoU>=0.3) {hit}/{cov} = {hit / max(cov, 1):.1%}", flush=True)
    D = np.load(cfg["dets"]); D = D[(D[:, 6] > 0) & ((D[:, 2] + D[:, 4]) / 2 < TOP)]
    full = dedupe(confirm(fill(named, frames, max_gap, min_score), D))
    rows = [(f, tm, *b, src, sc) for tm, d in full.items() for f, (b, src, sc) in d.items()]
    np.save(out, np.array(rows, np.float32))
    n = len(frames)
    print("coverage", {tm: f"{len(d) / n:.0%}" for tm, d in full.items()})


if __name__ == "__main__":
    main()
