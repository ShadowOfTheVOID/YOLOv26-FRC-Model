"""Annotated review clip: robot names, each shot flashed with its shooter,
running per-robot makes (makes from the colour counter shared among shots
at that hub 0.2-2 s before, as attribute.py credits them)."""
import json, sys
from collections import defaultdict
import cv2, numpy as np
video, attr, colour, out, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
ROSTER = {4065: "blue", 4414: "blue", 1323: "blue", 8613: "red", 6800: "red", 254: "red"}
A = json.load(open(attr)); H = np.load(attr.replace(".json", "_slots.npy"))
L = sorted(A["launches"]); lt = np.array([l[0] for l in L])
col = json.load(open(colour))
makes, prev = [], {"red": 0, "blue": 0}
for t, red, blue in col["timeline"]:
    for a, v in (("red", red), ("blue", blue)):
        makes += [(t, a)] * max(0, v - prev[a]); prev[a] = max(prev[a], v)
credit_at = []                                   # (t, team, share)
for t, a in makes:
    lo, hi = np.searchsorted(lt, t - 2.0), np.searchsorted(lt, t - 0.2)
    c = [L[i][1] for i in range(lo, hi) if ROSTER[L[i][1]] == a]
    for tm in c:
        credit_at.append((t, tm, 1 / len(c)))
fps = 60
cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
w = cv2.VideoWriter(out + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
f = int(t0 * fps)
byf = defaultdict(list)
for r in H:
    byf[int(r[0])].append(r)
while f < t1 * fps:
    ok, img = cap.read()
    if not ok: break
    if f % 2 == 0:
        t = f / fps
        for _, tm, x1, y1, x2, y2, seen in byf.get(f, []):
            tm = int(tm); c = (0, 0, 255) if ROSTER[tm] == "red" else (255, 140, 0)
            if not seen: continue
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 3)
            cv2.putText(img, str(tm), (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, 3, cv2.LINE_AA)
        for lt0, tm, how, (px, py) in L:
            if lt0 <= t <= lt0 + 0.6:
                cv2.circle(img, (px, py), 16, (0, 255, 0), 3)
                cv2.putText(img, f"shot {tm}", (px + 18, py), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        tally = defaultdict(float)
        for tc, tm, sh in credit_at:
            if tc <= t: tally[tm] += sh
        cv2.rectangle(img, (10, 720), (430, 1070), (0, 0, 0), -1)
        cv2.putText(img, "makes credited (experimental)", (20, 755), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        for i, tm in enumerate([4065, 4414, 1323, 8613, 6800, 254]):
            c = (0, 0, 255) if ROSTER[tm] == "red" else (255, 140, 0)
            cv2.putText(img, f"{tm:>5}  {tally[tm]:6.1f}", (30, 805 + 42 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, 2, cv2.LINE_AA)
        w.write(cv2.resize(img, (1280, 720)))
    f += 1
w.release()
print("written")
