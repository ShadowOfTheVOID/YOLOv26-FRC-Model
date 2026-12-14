"""Read bumper numbers on robot boxes every `step` frames; cache the reads."""
import json, sys
import cv2, numpy as np
from rapidocr_onnxruntime import RapidOCR
dets, video, out, step = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
ocr = RapidOCR()
d = np.load(dets)
d = d[(d[:, 6] > 0) & (d[:, 5] >= 0.3) & ((d[:, 2] + d[:, 4]) / 2 < 690)]
cap = cv2.VideoCapture(video)
reads = []
frames = sorted(set(int(f) for f in d[:, 0] if int(f) % step == 0))
want = set(frames)
f = -1
n = 0
while True:
    ok = cap.grab()
    if not ok:
        break
    f += 1
    if f not in want:
        continue
    ok, img = cap.retrieve()
    n += 1
    for _, x1, y1, x2, y2, c, k in d[d[:, 0] == f]:
        w, h = x2 - x1, y2 - y1
        crop = img[int(max(0, y1 - .15 * h)):int(y2 + .15 * h), int(max(0, x1 - .15 * w)):int(x2 + .15 * w)]
        if crop.size == 0:
            continue
        res, _ = ocr(cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), use_cls=False)
        for r in res or []:
            reads.append([f, float(x1), float(y1), float(x2), float(y2), r[1], float(r[2])])
    if n % 100 == 0:
        print(n, len(frames), len(reads), flush=True)
json.dump(reads, open(out, "w"))
print("done", len(reads))
