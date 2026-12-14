"""Rough check of per-robot output: each team's division fuel OPR (least
squares on every match's hubScore.totalCount, from TBA) as a share of its
alliance, against attribute.py's shares. Not ground truth -- Einstein roles
differ from division ones -- but it tells which estimator carries signal:
an equal split scores 10.4% mean share error on E8 + E1.

TBA_AUTH_KEY in the environment (or a proxy that adds it).
python opr_check.py e8.json:2026cur,2026dal e1.json:2026new,2026arc  (attr output beside each config)
"""
import json, os, sys, urllib.request
from pathlib import Path
import numpy as np
B = "https://www.thebluealliance.com/api/v3/"
def get(p):
    key = os.environ.get("TBA_AUTH_KEY")
    h = {"User-Agent": "tbavid"}           # urllib's default agent is refused (403)
    if key:
        h["X-TBA-Auth-Key"] = key
    rq = urllib.request.Request(B + p, headers=h)
    return json.load(urllib.request.urlopen(rq))
def opr(ev):
    rows, y, idx = [], [], {}
    for m in get(f"event/{ev}/matches"):
        if not m.get("score_breakdown"): continue
        for al in ("red", "blue"):
            ts = [int(t[3:]) for t in m["alliances"][al]["team_keys"]]
            rows.append([idx.setdefault(t, len(idx)) for t in ts]); y.append(m["score_breakdown"][al]["hubScore"]["totalCount"])
    A = np.zeros((len(rows), len(idx)))
    for i, r in enumerate(rows): A[i, r] = 1
    x = np.linalg.lstsq(A, np.array(y, float), rcond=None)[0]
    return {t: x[i] for t, i in idx.items()}
errs = []
KEY = os.environ.get("KEY", "makes_by_robot")
for arg in sys.argv[1:]:
    cfgp, evs = arg.split(":"); cfg = json.load(open(cfgp))
    o = {}
    for ev in evs.split(","): o.update({t: v for t, v in opr(ev).items()})
    res = json.load(open(sys.argv[0].replace("opr_check.py", "") + cfg.get("attr", Path(cfgp).stem + "_attr.json")))["res"]
    for a, ts in cfg["roster"].items():
        so = sum(o[t] for t in ts); sm = sum(res[KEY][str(t)] or 0 for t in ts) or 1
        e = sum(abs(o[t] / so - (res[KEY][str(t)] or 0) / sm) for t in ts) / 3; errs.append(e)
        print(cfgp, a, " ".join(f"{t}: {(res[KEY][str(t)] or 0) / sm:.0%} vs {o[t] / so:.0%}" for t in ts), f"err {e:.0%}")
print(f"mean share error {np.mean(errs):.1%}")
