"""Sheets for labelling shots by eye: a random sample of the flights that
reached a hub, each drawn at its launch with the path so far and every robot
box numbered but NOT named, so the label is blind to what attribute.py said.

python audit.py video.mp4 attr.json dets.npy fps out_prefix [n] [seed]
Writes out_prefix_K.jpg (6 flights a sheet) and out_prefix.json (the sample).
"""
import json, random, sys
import cv2, numpy as np
video, attr, dets, fps, pre = sys.argv[1:6]
fps = float(fps); n = int(sys.argv[6]) if len(sys.argv) > 6 else 24
random.seed(int(sys.argv[7]) if len(sys.argv) > 7 else 7)
F = json.load(open(attr))["flights"]
S = sorted(random.sample(range(len(F)), n))
D = np.load(dets); D = D[(D[:, 6] > 0) & (D[:, 5] >= 0.3)]
cap = cv2.VideoCapture(video)
def frame(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); return cap.read()[1]
tiles, meta = [], []
for j, i in enumerate(S):
    t0, hub, who, pts = F[i]
    f0 = int(round(t0 * fps)); x0, y0 = pts[0][1], pts[0][2]
    row = []
    for df in (-int(0.3 * fps), 0):
        img = frame(f0 + df)
        boxes = D[D[:, 0] == f0]
        for k, (_, a, b, c, d, cf, cl) in enumerate(boxes):
            col = (255, 140, 0) if cl == 1 else (0, 0, 255)
            cv2.rectangle(img, (int(a), int(b)), (int(c), int(d)), col, 1)
            cv2.putText(img, str(k), (int(a), int(b) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if df == 0:
            for (_, px, py), (_, qx, qy) in zip(pts, pts[1:]):
                cv2.line(img, (px, py), (qx, qy), (0, 255, 0), 2)
            cv2.circle(img, (x0, y0), 10, (0, 255, 0), 2)
        cx = int(min(max(x0 - 300, 0), 1920 - 600)); cy = int(min(max(y0 - 200, 0), 1080 - 400))
        crop = cv2.resize(img[cy:cy + 400, cx:cx + 600], (720, 480))
        cv2.putText(crop, f"#{j} {t0:.1f}s {'-0.3s' if df else 'launch'} -> {hub} hub", (8, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        row.append(crop)
    tiles.append(np.hstack(row)); meta.append({"id": j, "flight": i, "t0": t0, "hub": hub, "said": who})
for k in range(0, len(tiles), 3):
    cv2.imwrite(f"{pre}_{k // 3}.jpg", np.vstack(tiles[k:k + 3]))
json.dump(meta, open(pre + ".json", "w"), indent=1)
print(len(tiles))
