import json, random, sys
import cv2, numpy as np
video, attr, out, mode = sys.argv[1:5]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
RED = {8613, 6800, 254}
A = json.load(open(attr)); H = np.load(attr.replace(".json", "_slots.npy"))
cap = cv2.VideoCapture(video)
def frame(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); return cap.read()[1]
def draw(img, f):
    for _, tm, x1, y1, x2, y2, seen in H[H[:, 0] == f]:
        tm = int(tm); c = (0, 0, 255) if tm in RED else (255, 140, 0)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 3 if seen else 1)
        cv2.putText(img, f"{tm}" + ("" if seen else "?"), (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)
    return img
if mode == "slots":
    tiles = []
    for s in range(10, 175, 20):
        f = s * 60; img = draw(frame(f), f)[:700]
        cv2.putText(img, f"{s}s", (20, 690), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(img, (960, 350)))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]))
else:
    random.seed(seed)
    L = sorted(random.sample(A["launches"], 8))
    tiles = []
    for t, who, how, (px, py) in L:
        f = int(round(t * 60)); row = []
        for df in (0, 10, 20):
            img = draw(frame(f + df), f + df)
            cv2.circle(img, (px, py), 14, (0, 255, 0), 2)
            x0 = int(min(max(px - 360, 0), 1200)); y0 = int(min(max(py - 300, 0), 660))
            crop = img[y0:y0 + 420, x0:x0 + 720].copy()
            cv2.putText(crop, f"{t:.1f}s +{df}f -> {who} ({how})", (8, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            row.append(crop)
        tiles.append(np.hstack(row))
    cv2.imwrite(out, np.vstack(tiles[:4])); cv2.imwrite(out.replace(".jpg", "_b.jpg"), np.vstack(tiles[4:]))
