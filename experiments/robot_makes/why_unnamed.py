"""Why shots reaching a hub got no shooter: was a robot detected where the ball started, of
which alliance, and was it named. python why_unnamed.py attr.json cfg.json fps"""
import json, sys, numpy as np
from collections import Counter
attr, cfgp, fps = sys.argv[1], sys.argv[2], float(sys.argv[3])
F = json.load(open(attr))["flights"]; cfg = json.load(open(cfgp))
D = np.load(cfg["dets"]); R = D[D[:, 6] > 0]
H = np.load(attr.replace(".json", "_slots.npy"))     # f, team, box, seen
roster = {t: a for a, ts in cfg["roster"].items() for t in ts}
fr = {}
for r in R: fr.setdefault(int(r[0]), []).append(r)
hs = {}
for h in H: hs.setdefault(int(h[0]), []).append(h)
def inside(b, x, y, g=0.3):
    w, h = b[2] - b[0], b[3] - b[1]
    return b[0] - g * w <= x <= b[2] + g * w and b[1] - g * h <= y <= b[3] + g * h
c = Counter()
for t0, a, who, p in F:
    if who is not None: continue
    x, y = p[0][1], p[0][2]; vy = (p[min(5, len(p) - 1)][2] - y)
    if vy >= -3: continue                       # rising only
    f = int(round(t0 * fps)); k = 1 if a == "blue" else 2
    dets = [r for df in range(-3, 1) for r in fr.get(f + df, []) if inside(r[1:5], x, y)]
    if not dets: c["no robot detected there"] += 1; continue
    if not any(int(r[6]) == k and r[5] >= 0.3 for r in dets):
        c["only the other alliance's / weak box there"] += 1; continue
    named = [h for df in range(-3, 1) for h in hs.get(f + df, []) if h[6] and inside(h[2:6], x, y) and roster[int(h[1])] == a]
    c["own-alliance box there, named" if named else "own-alliance box there, NO NAME"] += 1
print(attr, dict(c))
# distance from first point to the nearest robot box of the alliance (any det, conf>=.1) and nearest named one
dd, dn = [], []
for t0, a, who, p in F:
    if who is not None: continue
    x, y = p[0][1], p[0][2]
    if p[min(5, len(p) - 1)][2] - y >= -3: continue
    f = int(round(t0 * fps)); k = 1 if a == "blue" else 2
    def dist(b): return max(b[0] - x, 0, x - b[2]) + max(b[1] - y, 0, y - b[3])
    ds = [dist(r[1:5]) for df in range(-10, 1) for r in fr.get(f + df, []) if int(r[6]) == k]
    dd.append(min(ds) if ds else 9999)
    ns = [dist(h[2:6]) for df in range(-60, 1) for h in hs.get(f + df, []) if roster[int(h[1])] == a and h[6]]
    dn.append(min(ns) if ns else 9999)
dd, dn = np.array(dd), np.array(dn)
for lim in (20, 60, 150, 400):
    print(f"  within {lim}px: any own-colour box {np.mean(dd <= lim):.0%}, a named one (last 1 s) {np.mean(dn <= lim):.0%}")
