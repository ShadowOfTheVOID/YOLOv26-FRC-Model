"""Name the robots over TIME: one team is one robot and cannot teleport.

attribute.appearance_names names every frame on its own, and a doubtful crop
flips to a teammate for a frame or two: 2046's name jumped more than a robot's
width 208 times on E1, and 20-58% of the shots of six robots fell within half
a second of such a jump. Here a beam search over the whole match picks the
sequence of names with the best appearance evidence, paying for each jump.

    python smooth_names.py e8/cfg.json e4/cfg.json ...    held-out test
"""
import itertools, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

LAM, JUMP, SPARE, BEAM = 0.5, 2.0, 1.0, 12


def smooth(frames, P, M, lam=LAM, jump=JUMP, spare=SPARE, beam=BEAM):
    """frames: [(f, [crop index])] one alliance; P[i] = {0,1,2} probabilities.
    -> {crop index: team slot}. A spare box (a double detection, a person)
    may stay unnamed at a cost."""
    n = P.shape[1]
    L = lam * np.log(np.clip(P, 1e-3, 1))
    hyp = [(0.0, (None,) * n, None)]            # score, last (f, cx, cy, w) per team, history
    for f, ii in frames:
        ii = sorted(ii, key=lambda i: -P[i].max())[:4]
        geo = [(f, (M[i, 1] + M[i, 3]) / 2, (M[i, 2] + M[i, 4]) / 2, max(M[i, 3] - M[i, 1], 1.0)) for i in ii]
        opts = [o for o in itertools.product(range(-1, n), repeat=len(ii))
                if len({x for x in o if x >= 0}) == sum(x >= 0 for x in o)]
        base = [sum(L[i, t] if t >= 0 else -spare for i, t in zip(ii, o)) for o in opts]
        new = {}
        for s, last, h in hyp:
            J = [[0.0] * n for _ in ii]
            for a, g in enumerate(geo):
                for t in range(n):
                    if last[t] is not None:
                        lf, lx, ly, lw = last[t]
                        over = math.hypot(g[1] - lx, g[2] - ly) / lw - 1.0 - 0.08 * (f - lf)
                        if over > 0:
                            J[a][t] = min(jump, 2 * jump * over)
            for o, b in zip(opts, base):
                v = s + b - sum(J[a][t] for a, t in enumerate(o) if t >= 0)
                key = o if len(o) else last
                if (key, last) in new and new[(key, last)][0] >= v:
                    continue
                new[(key, last)] = (v, o, last, h)
        top = sorted(new.values(), key=lambda x: -x[0])
        hyp, seen = [], set()
        for v, o, last, h in top:
            l2 = list(last)
            for a, t in enumerate(o):
                if t >= 0:
                    l2[t] = geo[a]
            l2 = tuple(l2)
            if l2 in seen:
                continue
            seen.add(l2)
            hyp.append((v, l2, (h, [(i, t) for i, t in zip(ii, o) if t >= 0])))
            if len(hyp) >= beam:
                break
    out, h = {}, hyp[0][2]
    while h is not None:
        out.update(h[1]); h = h[0]
    return out


def evidence(cfg):
    import attribute as A
    from sklearn.preprocessing import normalize
    roster = {int(t): a for a, ts in cfg["roster"].items() for t in ts}
    X = normalize(np.load(cfg["emb"])); M = np.load(cfg["emb"].replace(".npy", "_meta.npy"))
    key = {(int(r[0]), round(float(r[1]))): i for i, r in enumerate(M)}
    lab = defaultdict(Counter)
    for f, x1, y1, x2, y2, text, sc in json.load(open(cfg["ocr"])):
        t = A.to_team(text, roster); i = key.get((int(f), round(x1)))
        if t is not None and i is not None:
            lab[i][t] += sc
    return roster, X, M, {i: c.most_common(1)[0][0] for i, c in lab.items()}


def probs(X, lab, teams):
    """P[crop][team of this alliance]; 0.02 at least, so elimination can still
    name a team whose bumper was hardly ever read."""
    from sklearn.linear_model import LogisticRegression
    idx = np.array(sorted(lab)); y = np.array([lab[i] for i in idx])
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(X[idx], y)
    p = clf.predict_proba(X); cl = list(clf.classes_)
    Q = np.stack([p[:, cl.index(t)] if t in cl else np.zeros(len(X)) for t in teams], 1)
    Q = Q / np.maximum(Q.sum(1, keepdims=True), 1e-9)
    return np.clip(Q, 0.02, 1)


def alliance_frames(M, k):
    fr = defaultdict(list)
    for i in np.flatnonzero(M[:, 5].astype(int) == k):
        fr[int(M[i, 0])].append(int(i))
    return sorted(fr.items())


def names(cfg):
    """frame -> {team: box}, as appearance_names(hold=False) gives it."""
    roster, X, M, lab = evidence(cfg); out = defaultdict(dict)
    for al, k in (("blue", 1), ("red", 2)):
        ts = [int(t) for t in cfg["roster"][al]]; P = probs(X, lab, ts)
        for i, t in lab.items():                # a bumper read on this very crop
            if t in ts:
                P[i] = 0.005; P[i, ts.index(t)] = 0.99
        for i, t in smooth(alliance_frames(M, k), P, M).items():
            out[int(M[i, 0])][ts[t]] = tuple(float(v) for v in M[i, 1:5])
    return dict(out)


def test(path):
    from scipy.optimize import linear_sum_assignment
    cfg = json.load(open(path)); roster, X, M, lab = evidence(cfg); R = {}
    grid = [(l, j) for l in (0.25, 0.5, 1.0) for j in (2.0, 4.0, 8.0)]
    for fold in range(4):
        hid = {i for i in lab if int(M[i, 0] / cfg["fps"] // 10) % 4 == fold}
        tr = {i: t for i, t in lab.items() if i not in hid}
        for al, k in (("blue", 1), ("red", 2)):
            ts = [int(t) for t in cfg["roster"][al]]; P = probs(X, tr, ts); fr = alliance_frames(M, k)
            for i, t in tr.items():
                if t in ts:
                    P[i] = 0.005; P[i, ts.index(t)] = 0.99
            old = {}
            for f, ii in fr:
                r, c = linear_sum_assignment(-np.log(P[ii])); sure = {a for a, b in zip(r, c) if P[ii[a], b] >= .5}
                for a, b in zip(r, c):
                    if a in sure or len(sure - {a}) == 2:
                        old[ii[a]] = b
            H = [i for i in hid if lab[i] in ts and int(M[i, 5]) == k]
            for g in ["now"] + grid:
                s = old if g == "now" else smooth(fr, P, M, *g, beam=12)
                e = R.setdefault(g, [0, 0, 0]); e[0] += sum(i in s and ts[s[i]] == lab[i] for i in H)
                e[1] += sum(i in s for i in H); e[2] += len(H)
    return path, R


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(4) as p:
        res = dict(p.map(test, sys.argv[1:], chunksize=1))
    acc = lambda ms, g: np.mean([res[m][g][0] / res[m][g][2] for m in ms])
    grid = [g for g in next(iter(res.values())) if g != "now"]
    for g in ["now"] + grid:
        print(g, " ".join(f"{res[m][g][0] / res[m][g][2]:.1%} (named {res[m][g][1] / res[m][g][2]:.0%})" for m in res), f"mean {acc(res, g):.1%}")
    for m in res:
        g = max(grid, key=lambda g: acc([x for x in res if x != m], g))
        print("held out", m, "now", f"{acc([m], 'now'):.1%}", "picked on the others", g, f"{acc([m], g):.1%}")
