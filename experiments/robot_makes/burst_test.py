"""Hide named shots; does who_shot find them, and do the ranges hold?

Two ways of hiding, because shots go unnamed for both reasons: scattered
(the trace failed) and 5 s stretches (the robot was out of view; the hidden
robot is marked out of view, which favours the elimination rule).

    python burst_test.py e8 e4 e1 e5     (<m>.json, <m>_sm.json, <m>_sm_slots.npy)
"""
import json, sys
import numpy as np
from guess_teams import tba
from prior import estimate, priors, split_unseen, who_shot, visibility
rng = np.random.default_rng(3)
R = {}
for m in sys.argv[1:]:
    cfg = json.load(open(f"{m}.json")); d = json.load(open(f"{m}_sm.json")); H = np.load(f"{m}_sm_slots.npy")
    pr = priors(f"2026cmptx_sf{m[1]}m1", cfg["roster"], tba)
    for al, ts in cfg["roster"].items():
        F = [x for x in d["flights"] if x[1] == al and x[2]]
        y = np.array([ts.index(x[2]) for x in F]); full = np.bincount(y, minlength=3) / len(F)
        T = np.array([x[0] for x in F]); pl = np.array([d["res"]["placed"][str(t)] for t in ts])
        for sc in ("scattered", "stretches"):
            for _ in range(6):
                off = rng.random((3, 80)) > pl[:, None]
                hid = rng.random(len(F)) < .55 if sc == "scattered" else off[y, (T // 5).astype(int) % 80]
                if hid.all() or not hid.any():
                    continue
                G = [x[:2] + [None if h else x[2]] + x[3:] for x, h in zip(F, hid)]
                S = H if sc == "scattered" else H[~off[[ts.index(int(t)) if int(t) in ts else 0 for t in H[:, 1]],
                                                     (H[:, 0] / cfg["fps"] // 5).astype(int) % 80]]
                sh, lo, hi = estimate(G, al, ts, pr, S, cfg["fps"], n=60)
                seen = {t: int((y[~hid] == k).sum()) for k, t in enumerate(ts)}
                old = split_unseen(seen, int(hid.sum()), pr)
                un = [x for x, h in zip(G, hid) if h]
                P = who_shot([x for x, h in zip(G, hid) if not h], un, ts, pr, visibility(S, cfg["fps"], un, ts))
                R.setdefault(sc, []).append([np.mean([abs(old[t] - full[k]) for k, t in enumerate(ts)]),
                    np.mean([abs(sh[t] - full[k]) for k, t in enumerate(ts)]), np.mean(P.argmax(1) == y[hid]),
                    np.mean([lo[t] <= full[k] <= hi[t] for k, t in enumerate(ts)])])
for sc, v in R.items():
    a = np.mean(v, 0)
    print(f"{sc:10} share error: history only {a[0]:.1%}, with bursts {a[1]:.1%} | hidden shots right {a[2]:.0%} | 80% range holds {a[3]:.0%}")
