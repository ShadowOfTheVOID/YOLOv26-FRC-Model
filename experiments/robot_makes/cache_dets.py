"""Run a model once over a video, keep every detection >= 0.1 per frame.

The detector is most of scout_match's time (~30 min for 3 min of 60 fps video
on 4 CPU cores), so it runs on the GPU when there is one: CUDA, else Apple's
MPS. Boxes are copied to the CPU before numpy -- .numpy() on a GPU tensor
raises, which the CPU-only runs here never hit.
"""
import sys, numpy as np
import torch
from ultralytics import YOLO


def device():
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


weights, video, out = sys.argv[1:4]
m = YOLO(weights)
dev = device()
print("device", dev, flush=True)
rows = []
for i, r in enumerate(m.predict(video, stream=True, imgsz=960, conf=0.1, max_det=1000, verbose=False,
                                device=dev, half=dev == 0)):
    b = r.boxes.cpu()
    if len(b):
        a = np.concatenate([np.full((len(b), 1), i), b.xyxy.numpy(), b.conf.numpy()[:, None], b.cls.numpy()[:, None]], 1)
        rows.append(a.astype(np.float32))
    if i % 600 == 0:
        print(i, flush=True)
np.save(out, np.concatenate(rows))
print("done", i + 1)
