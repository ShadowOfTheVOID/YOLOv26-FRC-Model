"""Two checks of per-robot makes that need no hand count, over every match run.

1. OPR: each robot's share of its alliance's makes against its division fuel
   OPR share (least squares on official hub totals). A proxy: playoff roles
   differ from division ones. An equal split scores ~10%.
2. Repeat: an alliance that played twice (Daly in Einstein 8 and 4, Archimedes
   in Einstein 1 and 5) should split its makes similarly both times. Noise in
   the method shows up as disagreement; a real change of role would too, so a
   low number is evidence, a high one is not proof of error.

python evaluate.py variant cfg1.json cfg2.json ...   (reads <stem>_<variant>.json)
"""
import json, os, sys, urllib.request
from pathlib import Path
import numpy as np
DIV = {}
def get(p):
    h = {"User-Agent": "tbavid"}
    if os.environ.get("TBA_AUTH_KEY"):
        h["X-TBA-Auth-Key"] = os.environ["TBA_AUTH_KEY"]
    return json.load(urllib.request.urlopen(urllib.request.Request("https://www.thebluealliance.com/api/v3/" + p, headers=h)))
def division(team):
    return [e["key"] for e in get(f"team/frc{team}/events/2026/simple") if e["event_type"] == 3][0]
def opr(ev):
    if ev in DIV:
        return DIV[ev]
    rows, y, idx = [], [], {}
    for m in get(f"event/{ev}/matches"):
        if not m.get("score_breakdown"):
            continue
        for al in ("red", "blue"):
            ts = [int(t[3:]) for t in m["alliances"][al]["team_keys"]]
            rows.append([idx.setdefault(t, len(idx)) for t in ts]); y.append(m["score_breakdown"][al]["hubScore"]["totalCount"])
    A = np.zeros((len(rows), len(idx)))
    for i, r in enumerate(rows):
        A[i, r] = 1
    x = np.linalg.lstsq(A, np.array(y, float), rcond=None)[0]
    DIV[ev] = {t: x[i] for t, i in idx.items()}
    return DIV[ev]
variant, cfgs = sys.argv[1], sys.argv[2:]
key = os.environ.get("KEY", "makes_by_robot")
shares, errs, eq = {}, [], []
for cp in cfgs:
    cfg = json.load(open(cp)); res = json.load(open(f"{Path(cp).stem}_{variant}.json"))["res"]
    for al, ts in cfg["roster"].items():
        o = opr(division(ts[0])); so = sum(o[t] for t in ts)
        v = [res[key][str(t)] or 0 for t in ts]; sv = sum(v) or 1
        s = {t: v[i] / sv for i, t in enumerate(ts)}
        shares[(Path(cp).stem, tuple(sorted(ts)))] = s
        errs.append(np.mean([abs(s[t] - o[t] / so) for t in ts]))
        eq.append(np.mean([abs(1 / 3 - o[t] / so) for t in ts]))
rep = []
by_al = {}
for (m, ts), s in shares.items():
    by_al.setdefault(ts, []).append((m, s))
for ts, xs in by_al.items():
    if len(xs) == 2:
        (m1, a), (m2, b) = xs
        d = np.mean([abs(a[t] - b[t]) for t in ts]); rep.append(d)
        print(f"  repeat {ts}: {m1} " + " ".join(f"{t}:{a[t]:.0%}" for t in ts) + f" | {m2} " + " ".join(f"{t}:{b[t]:.0%}" for t in ts) + f"  diff {d:.0%}")
print(f"{variant}: OPR share error {np.mean(errs):.1%} (equal split {np.mean(eq):.1%}) over {len(errs)} alliances; "
      f"repeat diff {np.mean(rep):.1%} over {len(rep)} alliances")
