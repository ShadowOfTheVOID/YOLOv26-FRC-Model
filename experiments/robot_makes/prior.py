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
