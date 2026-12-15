"""Which match is this video? Bumper reads -> the TBA match whose six teams fit them.

    python guess_teams.py ocr.json [colour.json]

Real teams are read tens to hundreds of times a match (E1: 868 13 times,
the rest 53-267), misreads a few times each. The most-read numbers are looked
up on TBA; every 2026 match they played is scored by how many reads its six
teams explain (attribute.to_team: one wrong digit allowed on 4-digit numbers,
upside-down bumpers too). Matches with the same six teams (a best-of-three
final) are told apart by the colour counter's alliance totals against each
match's official hub totals, when colour.json is given.
"""
import json, os, sys, urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attribute import FIX, UPSIDE, to_team

CACHE = {}


def tba(path):
    if path not in CACHE:
        h = {"User-Agent": "tbavid"}
        if os.environ.get("TBA_AUTH_KEY"):
            h["X-TBA-Auth-Key"] = os.environ["TBA_AUTH_KEY"]
        try:
            CACHE[path] = json.load(urllib.request.urlopen(urllib.request.Request(
                "https://www.thebluealliance.com/api/v3/" + path, headers=h)))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            CACHE[path] = None
    return CACHE[path]


def candidates(texts, n=8):
    """Most-read plausible team numbers (as read and turned 180 degrees)."""
    c = Counter()
    for t in texts:
        for s in (t, "".join(UPSIDE[ch] for ch in reversed(t)) if all(ch in UPSIDE for ch in t) else ""):
            d = "".join(ch for ch in s.translate(FIX) if ch.isdigit())
            if 2 <= len(d) <= 5 and d[0] != "0" and d == s.translate(FIX):
                c[int(d)] += 1
    return c.most_common(n)


def guess(texts, colour=None, year=2026, verbose=True):
    cands = candidates(texts)
    if verbose:
        print("most-read numbers:", ", ".join(f"{t} ({k})" for t, k in cands))
    matches = {}
    for team, _ in cands:
        for m in tba(f"team/frc{team}/matches/{year}/simple") or []:
            matches[m["key"]] = m
    scored = []
    for key, m in matches.items():
        keys = [(t[3:], al) for al in ("red", "blue") for t in m["alliances"][al]["team_keys"]]
        if not all(t.isdigit() for t, _ in keys):
            continue                          # offseason B teams (1323B)
        roster = {int(t): al for t, al in keys}
        if len(roster) != 6:
            continue
        hits = Counter(to_team(t, roster) for t in texts)
        hits.pop(None, None)
        # every team must be read at least once: a match that explains the
        # same reads with five of its six teams is a different match
        scored.append((sum(hits.values()), min(hits.get(t, 0) for t in roster), key, roster))
    if not scored:
        return None
    best = max(s[0] for s in scored)
    top = [s for s in scored if s[0] == best]
    if verbose:
        for s in sorted(scored, reverse=True)[:5]:
            print(f"  {s[2]:24} reads explained {s[0]:5}  fewest for one team {s[1]}")
    if len(top) > 1 and colour:
        def gap(s):
            sb = (tba(f"match/{s[2]}") or {}).get("score_breakdown") or {}
            try:
                return sum(abs(sb[a]["hubScore"]["totalCount"] - colour[a]) for a in ("red", "blue"))
            except (KeyError, TypeError):
                return float("inf")
        top.sort(key=gap)
        if verbose:
            print("  same teams in", [s[2] for s in top], "-> closest hub totals:", top[0][2])
    s = top[0]
    return {"match": s[2], "roster": {al: sorted(t for t, a in s[3].items() if a == al) for al in ("blue", "red")},
            "ambiguous": [x[2] for x in top[1:]] if not colour else [], "fewest_reads": s[1]}


if __name__ == "__main__":
    texts = [r[5] for r in json.load(open(sys.argv[1]))]
    colour = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
    print(json.dumps(guess(texts, colour), indent=1))
