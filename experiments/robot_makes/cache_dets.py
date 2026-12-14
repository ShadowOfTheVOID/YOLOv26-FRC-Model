"""Run a model once over a video, keep every detection >= 0.1 per frame."""
import sys, numpy as np
from ultralytics import YOLO
weights, video, out = sys.argv[1:4]
m = YOLO(weights)
rows = []
for i, r in enumerate(m.predict(video, stream=True, imgsz=960, conf=0.1, max_det=1000, verbose=False)):
    b = r.boxes
    if len(b):
        a = np.concatenate([np.full((len(b), 1), i), b.xyxy.numpy(), b.conf.numpy()[:, None], b.cls.numpy()[:, None]], 1)
        rows.append(a.astype(np.float32))
    if i % 600 == 0:
        print(i, flush=True)
np.save(out, np.concatenate(rows))
print("done", i + 1)
