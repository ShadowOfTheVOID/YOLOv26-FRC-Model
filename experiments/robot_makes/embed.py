"""ResNet-18 embeddings of robot crops: every robot detection on chosen frames."""
import json, sys
import cv2, numpy as np, torch, torchvision
dets, video, out, step = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
torch.set_num_threads(4)
m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
m.fc = torch.nn.Identity(); m.eval()
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
d = np.load(dets)
d = d[(d[:, 6] > 0) & (d[:, 5] >= 0.3) & ((d[:, 2] + d[:, 4]) / 2 < 690)]
want = set(int(f) for f in d[:, 0] if int(f) % step == 0)
cap = cv2.VideoCapture(video)
rows, feats, batch, meta = [], [], [], []
def flush():
    if not batch: return
    x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
    with torch.no_grad(): feats.append(m(x).numpy())
    rows.extend(meta); batch.clear(); meta.clear()
f = -1
while cap.grab():
    f += 1
    if f not in want: continue
    img = cap.retrieve()[1]
    for _, x1, y1, x2, y2, c, k in d[d[:, 0] == f]:
        crop = img[int(max(0, y1)):int(y2), int(max(0, x1)):int(x2)]
        if crop.size == 0: continue
        crop = cv2.resize(crop, (128, 128))[:, :, ::-1].astype(np.float32) / 255
        batch.append((crop - mean) / std); meta.append([f, x1, y1, x2, y2, k, c])
    if len(batch) >= 64: flush()
    if f % 3000 == 0: print(f, len(rows), flush=True)
flush()
np.save(out, np.concatenate(feats)); np.save(out.replace(".npy", "_meta.npy"), np.array(rows, np.float32))
print("done", len(rows))
