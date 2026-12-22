"""What each team usually scores, from TBA matches played BEFORE this one.

Fuel OPR (least squares on the official hub counts) at the team's latest
event with at least MIN_MATCHES matches before this one -- for an Einstein
match that is its division. Never uses the match being scouted or later ones.
"""
import numpy as np

MIN_MATCHES = 5


def fuel_opr(matches, before):
    """{team: fuel per match} from TBA match dicts played before `before`."""
    rows, y, idx, played = [], [], {}, {}
    for m in matches or []:
        t = m.get("actual_time") or m.get("time") or 0
        sb = m.get("score_breakdown")
        if not sb or not t or t >= before:
            continue
        for al in ("red", "blue"):
            try:
                v = sb[al]["hubScore"]["totalCount"]
            except (KeyError, TypeError):
                continue
            ks = m["alliances"][al]["team_keys"]
            rows.append([idx.setdefault(k, len(idx)) for k in ks]); y.append(v)
            for k in ks:
                played[k] = played.get(k, 0) + 1
    if not rows:
        return {}
    A = np.zeros((len(rows), len(idx)))
    for i, r in enumerate(rows):
        A[i, r] = 1
    x = np.linalg.lstsq(A, np.array(y, float), rcond=None)[0]
    return {k: max(0.0, float(x[i])) for k, i in idx.items() if played[k] >= MIN_MATCHES}


def priors(match_key, roster, tba):
    """{team: usual fuel per match}, a team with no earlier event left out."""
    m = tba(f"match/{match_key}")
    before = m.get("actual_time") or m.get("time")
    year = match_key[:4]
    cache, out = {}, {}
    for t in [t for ts in roster.values() for t in ts]:
        evs = [e for e in tba(f"team/frc{t}/events/{year}/simple") or []
               if e["event_type"] in (0, 1, 2, 3, 4, 5)]      # official play only
        for e in sorted(evs, key=lambda e: e["start_date"], reverse=True):
            if e["key"] not in cache:
                cache[e["key"]] = fuel_opr(tba(f"event/{e['key']}/matches"), before)
            if f"frc{t}" in cache[e["key"]]:
                out[t] = cache[e["key"]][f"frc{t}"]
                break
    return out


def split_unseen(seen, unseen, prior, placed=None):
    """Each robot's share: its own seen shots plus its part of the unseen ones.

    The unseen are split by what each robot usually scores, times how often it
    was out of view when `placed` is given. A robot with no history gets its
    partners' average. With no history at all, the seen shots' split is used.
    """
    ts = list(seen)
    known = [prior[t] for t in ts if t in prior]
    if not known or sum(known) <= 0:
        s = sum(seen.values())
        return {t: seen[t] / s if s else 1 / len(ts) for t in ts}
    w = {t: prior.get(t, sum(known) / len(known)) * ((1 - placed[t]) if placed else 1) for t in ts}
    sw = sum(w.values()) or 1
    n = sum(seen.values()) + unseen
    return {t: (seen[t] + unseen * w[t] / sw) / n if n else w[t] / sw for t in ts}


# A robot fires a stream: the named shot nearest in time to another named shot
# is the same robot's 74-92% of the time (E1/E4/E5/E8). Picked on three
# matches and scored on the fourth, see burst_test.py.
BURST_S, BURST_VX, BASE_W, SEEN_W = 0.15, 150.0, 0.3, 0.5


def _vx(pts):
    t = np.array([q[0] for q in pts], float)
    return np.polyfit(t - t[0], [q[1] for q in pts], 1)[0] if len(pts) > 1 else 0.0


def visibility(slots, fps, flights, teams, back_s=0.5):
    """[flight][team]: was the robot in view in the half second before it?"""
    at = {}
    for r in slots:
        if r[6]:
            at.setdefault(int(r[1]), set()).add(int(r[0]))
    out = []
    for x in flights:
        f = int(x[0] * fps)
        out.append([any(g in at.get(t, ()) for g in range(f - int(back_s * fps), f + 1)) for t in teams])
    return np.array(out, bool).reshape(len(flights), len(teams))


def who_shot(named, unnamed, teams, usual, vis=None, weights=None):
    """[unnamed shot][team] probabilities: the robot of the named shots just
    before and after it going the same way, over each team's usual rate. A
    robot that was in view and that the ball was not traced to counts half."""
    h = np.array([usual[t] for t in teams], float)
    base = np.tile(h / h.sum(), (len(unnamed), 1))
    if vis is not None and len(unnamed):
        base = base * np.where(vis, SEEN_W, 1.0)
    P = BASE_W * base
    if len(named) and len(unnamed):
        tn, tu = np.array([x[0] for x in named]), np.array([x[0] for x in unnamed])
        vn, vu = np.array([_vx(x[3]) for x in named]), np.array([_vx(x[3]) for x in unnamed])
        K = np.exp(-abs(tu[:, None] - tn[None]) / BURST_S) * np.exp(-0.5 * ((vu[:, None] - vn[None]) / BURST_VX) ** 2)
        if weights is not None:
            K = K * weights
        for k, t in enumerate(teams):
            P[:, k] += K[:, [x[2] == t for x in named]].sum(1)
    return P / P.sum(1, keepdims=True)


def estimate(flights, alliance, teams, usual, slots=None, fps=60.0, n=0, sd=0.55, seed=0):
    """(share {team}, low, high): seen shots plus who_shot for the rest. With
    n, 10th-90th percentile over resampled shots and history off by sd."""
    F = [x for x in flights if x[1] == alliance]
    named, un = [x for x in F if x[2] in teams], [x for x in F if x[2] not in teams]
    seen = np.array([sum(x[2] == t for x in named) for t in teams], float)
    known = [usual[t] for t in teams if usual.get(t, 0) > 0]
    # no history at all: fall back on the split of the shots we did see
    u = ({t: max(usual.get(t, np.mean(known)), 1e-6) for t in teams} if known
         else {t: v + 1e-6 for t, v in zip(teams, seen)})
    if not F:
        z = {t: 0.0 for t in teams}
        return z, z, z
    vis = visibility(slots, fps, un, teams) if slots is not None else None
    one = lambda s, uu, w=None: (s + who_shot(named, un, teams, uu, vis, w).sum(0)) / len(F)
    share = one(seen, u)
    lo = hi = share
    if n:
        rng = np.random.default_rng(seed)
        cols = [np.array([x[2] == t for x in named], bool) for t in teams]
        blk = np.unique([int(x[0] // 5) for x in named], return_inverse=True)[1] if named else None
        nb = int(blk.max()) + 1 if named else 0
        D = []
        for _ in range(n):
            # whole 5 s blocks: shots come in bursts, and drawing them one by
            # one made ranges that held the truth 70% of the time, not 80%
            w = np.bincount(rng.integers(0, nb, nb), minlength=nb)[blk] if named else None
            if named and not w.any():
                w = None
            s = np.array([w[c].sum() for c in cols], float) * len(named) / max(w.sum(), 1) if w is not None else seen
            D.append(one(s, {t: v * np.exp(rng.normal(0, sd)) for t, v in u.items()}, w))
        lo, hi = np.percentile(D, [10, 90], axis=0)
    z = lambda a: {t: float(v) for t, v in zip(teams, a)}
    return z(share), z(lo), z(hi)
