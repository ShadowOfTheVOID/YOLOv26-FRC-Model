"""Shots credited to a robot, three frames each, for checking by eye. python shot_sheet.py attr.json fill.npy video fps out.jpg seed red_teams"""
"""Zoomed launch frames of named shots, with the fill boxes (thick = named by appearance, thin = tracked)."""
import json, random, sys, cv2, numpy as np
attr, fillp, video, fps, out, seed = sys.argv[1:7]; fps = float(fps); random.seed(int(seed))
F = [f for f in json.load(open(attr))["flights"] if f[2] is not None]
FL = np.load(fillp)
roster_red = set(int(x) for x in sys.argv[7].split(","))
S = sorted(random.sample(F, 6))
cap = cv2.VideoCapture(video); rows = []
for t0, a, who, p in S:
    f0 = int(round(t0 * fps)); row = []
    for df in (-30, -10, 0):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + df); img = cap.read()[1]
        for _, tm, x1, y1, x2, y2, src, sc in FL[FL[:, 0] == f0 + df]:
            c = (0, 0, 255) if int(tm) in roster_red else (255, 140, 0)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 3 if src == 1 else 1)
            cv2.putText(img, str(int(tm)), (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
        for q, r in zip(p, p[1:]):
            cv2.line(img, (q[1], q[2]), (r[1], r[2]), (0, 255, 0), 2)
        x0, y0 = p[0][1], p[0][2]
        cx = int(min(max(x0 - 400, 0), 1920 - 800)); cy = int(min(max(y0 - 300, 0), 690 - 500))
        crop = cv2.resize(img[cy:cy + 500, cx:cx + 800], (600, 375))
        cv2.putText(crop, f"{t0:.1f}s {df:+d}f said {who}", (8, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        row.append(crop)
    rows.append(np.hstack(row))
cv2.imwrite(out, np.vstack(rows))
