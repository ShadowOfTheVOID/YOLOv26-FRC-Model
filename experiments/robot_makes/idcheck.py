import json, sys
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from attribute import to_team
cfg = json.load(open(sys.argv[1])); pre = sys.argv[2]
roster = {int(t): a for a, ts in cfg["roster"].items() for t in ts}
X = normalize(np.load(f"{pre}_emb.npy")); M = np.load(f"{pre}_emb_meta.npy")
key = {(int(r[0]), round(float(r[1]))): i for i, r in enumerate(M)}
lab = {}
for f, x1, y1, x2, y2, text, sc in json.load(open(cfg["ocr"])):
    t = to_team(text, list(roster))
    i = key.get((int(f), round(x1)))
    if t is not None and i is not None:
        lab.setdefault(i, Counter())[t] += sc
idx = np.array(sorted(lab)); y = np.array([lab[i].most_common(1)[0][0] for i in idx])
print("labelled crops", len(idx), Counter(y.tolist()))
block = (M[idx, 0] // 600).astype(int)        # 10 s blocks
pred = np.zeros_like(y)
for b in np.unique(block):
    tr, te = block != b, block == b
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(X[idx[tr]], y[tr])
    # identity WITHIN the alliance the bumper colour gives (the model's class)
    P = clf.predict_proba(X[idx[te]])
    for j, row in zip(np.where(te)[0], P):
        al = roster[y[j]]               # true alliance: is the 3-way choice right?
        ok = [k for k, c in enumerate(clf.classes_) if roster[c] == al]
        pred[j] = clf.classes_[ok[int(np.argmax(row[ok]))]]
acc = (pred == y).mean()
print(f"held-out (10 s blocks) 3-way within alliance: {acc:.1%}")
for t in sorted(set(y)):
    m = y == t; print(" ", t, f"{(pred[m] == t).mean():.0%} of {m.sum()}", Counter(pred[m].tolist()).most_common(3))
