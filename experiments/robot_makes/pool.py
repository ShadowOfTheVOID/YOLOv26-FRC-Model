"""254 vs 9470: pool both matches' red robots into one classifier, as if all six were on one alliance."""
import json, sys
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from attribute import to_team
def load(cfgp, pre, al):
    cfg = json.load(open(cfgp)); roster = cfg["roster"][al]
    X = normalize(np.load(f"{pre}_emb.npy")); M = np.load(f"{pre}_emb_meta.npy")
    key = {(int(r[0]), round(float(r[1]))): i for i, r in enumerate(M)}
    lab = {}
    for f, x1, y1, x2, y2, text, sc in json.load(open(cfg["ocr"])):
        t = to_team(text, roster); i = key.get((int(f), round(x1)))
        if t is not None and i is not None: lab.setdefault(i, Counter())[t] += sc
    idx = np.array(sorted(lab))
    return X[idx], np.array([lab[i].most_common(1)[0][0] for i in idx]), (M[idx, 0] // 600).astype(int)
a = load("e8.json", "e8", "red"); b = load("e1.json", "e1", "red")
X = np.concatenate([a[0], b[0]]); y = np.concatenate([a[1], b[1]])
blk = np.concatenate([a[2], b[2] + 1000])
pred = np.zeros_like(y)
for k in np.unique(blk):
    te = blk == k
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(X[~te], y[~te]); pred[te] = clf.predict(X[te])
print(f"6-way held out: {(pred == y).mean():.1%}")
for t in sorted(set(y)):
    m = y == t; print(" ", t, f"{(pred[m] == t).mean():.0%} of {m.sum()}", Counter(pred[m].tolist()).most_common(4))
# the hard case: only 254 and 9470, two-way
m = np.isin(y, [254, 9470]); pred2 = np.zeros_like(y)
for k in np.unique(blk[m]):
    te = m & (blk == k); tr = m & ~te
    pred2[te] = LogisticRegression(max_iter=2000, C=2.0).fit(X[tr], y[tr]).predict(X[te])
print(f"254 vs 9470 alone: {(pred2[m] == y[m]).mean():.1%} of {m.sum()}")
