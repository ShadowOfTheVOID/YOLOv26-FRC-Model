"""Robot naming accuracy against bumper reads held out 10 s at a time:
per-frame naming vs naming whole tracks (attribute.track_names' rule).
python idcheck_tracks.py cfg.json"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
sys.path.insert(0, str(Path(__file__).resolve().parent))
import attribute as A
from tbavid.trackvis import BallTracker
cfg = json.load(open(sys.argv[1])); fps = cfg["fps"]
roster = {int(t): a for a, ts in cfg["roster"].items() for t in ts}
X = normalize(np.load(cfg["emb"])); M = np.load(cfg["emb"].replace(".npy", "_meta.npy"))
key = {(int(r[0]), round(float(r[1]))): i for i, r in enumerate(M)}
lab = {}
for f, x1, y1, x2, y2, text, sc in json.load(open(cfg["ocr"])):
    t = A.to_team(text, roster); i = key.get((int(f), round(x1)))
    if t is not None and i is not None:
        lab.setdefault(i, Counter())[t] += sc
idx = np.array(sorted(lab)); y = np.array([lab[i].most_common(1)[0][0] for i in idx])
d = np.load(cfg["dets"]); n = int(d[:, 0].max()) + 1
by = [[] for _ in range(n)]
for f, x1, y1, x2, y2, c, k in d:
    if (y1 + y2) / 2 < A.TOP_Y and k > 0:
        by[int(f)].append(((float(x1), float(y1), float(x2), float(y2)), float(c), int(k)))
trk = BallTracker(start_conf=0.3, max_missing=int(0.5 * fps), gate_sizes=0.8)
tid_of = {}; col = defaultdict(Counter); crops = defaultdict(list)
for f in range(n):
    cls = {tuple(b): k for b, c, k in by[f]}
    for tid, b in trk.update([(b, c) for b, c, k in by[f]]).items():
        col[tid]["blue" if cls.get(tuple(b)) == 1 else "red"] += 1
        i = key.get((f, round(b[0])))
        if i is not None:
            tid_of[i] = tid; crops[tid].append(i)
block = (M[idx, 0] // (10 * fps)).astype(int)
W = [int(w) for w in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0"])]
pos = {i: (tid, k) for tid, cs in crops.items() for k, i in enumerate(cs)}
pw = {w: np.zeros_like(y) for w in W}
pf = np.zeros_like(y); pt = np.zeros_like(y); tl = []
for b in np.unique(block):
    te = block == b
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(X[idx[~te]], y[~te])
    P = np.log(clf.predict_proba(X) + 1e-6); T = [int(t) for t in clf.classes_]
    for j in np.where(te)[0]:
        i = idx[j]; al = roster[y[j]]
        ok = [k for k, t in enumerate(T) if roster[t] == al]
        pf[j] = T[ok[int(np.argmax(P[i, ok]))]]
        tid = tid_of.get(i)
        for w in W:
            if tid is None:
                pw[w][j] = pf[j]; continue
            cs = crops[tid]; k = pos[i][1]
            ev = P[cs[max(0, k - w):k + w + 1]].sum(0); pw[w][j] = T[ok[int(np.argmax(ev[ok]))]]
        if tid is None:
            pt[j] = pf[j]; continue
        ev = P[crops[tid]].sum(0); pt[j] = T[ok[int(np.argmax(ev[ok]))]]; tl.append(len(crops[tid]))
print(f"{sys.argv[1]}: per frame {(pf == y).mean():.1%}, per track {(pt == y).mean():.1%} "
      f"of {len(y)} read crops (median track {int(np.median(tl))} crops)")
print("  window (crops each side):", {w: f"{(pw[w] == y).mean():.1%}" for w in W})
for t in sorted(set(y)):
    m = y == t; print(f"  {t}: frame {(pf[m] == t).mean():.0%} track {(pt[m] == t).mean():.0%} of {m.sum()}")
