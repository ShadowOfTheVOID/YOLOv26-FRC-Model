"""Does filling unseen shots from TBA history work? Hide shots we did name,
in 5 s stretches, and see which rule gives back the split before hiding.

Not circular: the target is the video's own split, not TBA's. What it cannot
show: whether that split is right, or how many unnamed flights are not shots.

    python hide_test.py fill e8.json e4.json e1.json e5.json   (as evaluate.py)
"""
import json, sys
from pathlib import Path
import numpy as np
from guess_teams import tba
from prior import priors, split_unseen
KEY = {"e8": "2026cmptx_sf8m1", "e4": "2026cmptx_sf4m1", "e1": "2026cmptx_sf1m1", "e5": "2026cmptx_sf5m1"}
rng = np.random.default_rng(0)
err = {}
for cp in sys.argv[2:]:
    m = Path(cp).stem; cfg = json.load(open(cp)); d = json.load(open(f"{m}_{sys.argv[1]}.json"))
    pr = priors(KEY[m], cfg["roster"], tba)
    placed = {int(t): v for t, v in d["res"]["placed"].items()}
    for al, ts in cfg["roster"].items():
        L = [(l[0], l[1]) for l in d["launches"] if l[1] in ts]
        full = {t: sum(x == t for _, x in L) for t in ts}; N = len(L)
        print(m, al, "usual/match", {t: round(pr.get(t, -1)) for t in ts}, "video", {t: f"{full[t]/N:.0%}" for t in ts})
        for sc in ("as often as really out of view", "all robots equally (50%)"):
            pl = {t: placed[t] if sc[1] == "s" else 0.5 for t in ts}
            for _ in range(200):
                hid = {t: rng.random(80) > pl[t] for t in ts}
                seen = {t: 0 for t in ts}
                for t0, t in L:
                    seen[t] += not hid[t][int(t0 // 5) % 80]
                u = N - sum(seen.values()); s = sum(seen.values()) or 1
                norm = {t: seen[t] / max(pl[t], .05) for t in ts}; sn = sum(norm.values()) or 1
                R = {"now: same split as seen": {t: seen[t] / s for t in ts},
                     "scaled up by time out of view": {t: norm[t] / sn for t in ts},
                     "TBA history": split_unseen(seen, u, pr),
                     "TBA history x time out of view": split_unseen(seen, u, pr, pl),
                     "TBA history alone, no video": split_unseen({t: 0 for t in ts}, 1, pr)}
                for k, v in R.items():
                    err.setdefault(sc, {}).setdefault(k, {}).setdefault((m, al), []).append(
                        np.mean([abs(v[t] - full[t] / N) for t in ts]))
for sc, R in err.items():
    print("\nhidden", sc)
    for k, v in R.items():
        a = [np.mean(x) for x in v.values()]
        print(f"  {k:32} {np.mean(a):.1%}   per alliance " + " ".join(f"{x:.0%}" for x in a))
