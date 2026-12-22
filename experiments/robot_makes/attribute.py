"""Who made each counted ball: per-robot makes for scouting (offline).

EXPERIMENTAL. Not wired into run.py. Measured on Einstein 8 only (2026-12-14).

Pipeline, each step cached:
  cache_dets.py  model detections, every frame (scout_relabel.pt)
  ocr_pass.py    bumper numbers on robot boxes, every 15th frame (RapidOCR)
  embed.py       ResNet-18 embedding of every robot box, every 3rd frame
  colour_e8.py   makes from the colour counter, timestamped (count_recording)
  attribute.py   this: name robots, find shots, credit makes
  idcheck.py     measures the robot naming on held-out bumper reads

Robot names: a classifier on the embeddings, trained on THIS match's bumper
reads (no hand labels). Held out in 10 s blocks it names the robot 97.3%
of the time within its alliance (per team 94-99%; 1,155 read crops) -- but
those are crops whose bumper was readable, the easy ones. One box per team
per frame (Hungarian on log-probability). By eye on 8 frames: ~1 wrong box
in 25.

Shots: a ball that REACHES a hub's zone, walked back from where it was
first seen to the first robot of that hub's alliance on its path (seen, or
last seen within 1.5 s); not one that starts inside an opposing robot (a
hopper parked by the other hub). A make from the colour counter is shared
among the shots at that hub 0.2-2 s before it.

E8 result: 591 / 553 makes, 87 / 51 with no shooter (85% credited).
By eye on 8 random shots: 6 right, 2 wrong (one is now filtered).

What was tried first and failed, on E8:
  * ShotCounter on model tracks: 36 of 1,234 makes credited (the model
    finds ~2.7 of 6 robots a frame).
  * Robots as fixed slots by position: swapped within 2 s side by side.
  * "A ball that leaves a robot": hopper balls on a robot driving away from
    the camera, balls pushed while intaking.
  * Names from bumper reads + elimination alone: half the shots checked
    went to the wrong red robot (8613 / 6800 / 254 crowd their hub).
  * Renaming each shot from reads on that spot: fixed none, broke one.

Needed before trusting it: per-robot truth for one match (a hand count, or
the team's own scouting entries), then measure, not eyeball.

Makes: colour counter (timestamped). Robots: short tracks (BallTracker on
robot boxes), each named by OCR votes against the six-team roster; a track
nobody has read is named by elimination (teams visibly claimed elsewhere are
out) and then by the nearest last-seen position. Launches: a ball that
leaves a robot -- clear of its box, moving a robot-width by itself AND
relative to the robot, upward -- or a ball first seen in the air, walked
back along its path to a robot. A make is credited to launches in the 0.2-2 s
before it that head toward that hub.
"""
import json
import math
import sys
from collections import Counter, defaultdict, deque

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tbavid.trackvis import BallTracker   # noqa: E402

TOP_Y = 690
RECENT_S = 1.0


def _c(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def grow(b, p):
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - p * w, b[1] - p * h, b[2] + p * w, b[3] + p * h)


def inside(b, pt):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


FIX = str.maketrans({"S": "5", "s": "5", "O": "0", "o": "0", "I": "1", "l": "1", "B": "8", "Z": "2", "G": "6"})


# A bumper on the far side of a robot facing away is read upside down:
# "S90h" is 4065, "0089" is 6800, "E198" is 8613 (E8 reads).
UPSIDE = {"0": "0", "1": "1", "2": "2", "5": "5", "S": "5", "6": "9", "9": "6",
          "8": "8", "E": "3", "h": "4", "L": "7", "Z": "2"}


def to_team(text, roster):
    """A bumper read -> a roster team, or None. Tried as read and turned
    180 degrees."""
    a = _to_team(text, roster)
    if a is not None:
        return a
    if all(ch in UPSIDE for ch in text) and len(text) >= 3:
        return _to_team("".join(UPSIDE[ch] for ch in reversed(text)), roster)
    return None


def _to_team(text, roster):
    """One wrong character allowed on 4-digit numbers, none on shorter ones
    (254 vs 2540 must not merge)."""
    t = "".join(ch for ch in text.translate(FIX) if ch.isdigit())
    if not t:
        return None
    best = []
    for team in roster:
        s = str(team)
        d = lev(t, s)
        if d == 0 or (d == 1 and len(s) >= 4 and len(t) >= 3):
            best.append((d, team))
    best.sort()
    if not best or (len(best) > 1 and best[0][0] == best[1][0]):
        return None
    return best[0][1]


def run(cfg, out=None, window=(0.2, 2.0), rename=False):
    fps = cfg["fps"]
    roster = {int(t): a for a, ts in cfg["roster"].items() for t in ts}
    d = np.load(cfg["dets"])
    n = int(d[:, 0].max()) + 1
    by = [[] for _ in range(n)]
    for f, x1, y1, x2, y2, c, k in d:
        if (y1 + y2) / 2 < TOP_Y:
            by[int(f)].append(((float(x1), float(y1), float(x2), float(y2)), float(c), int(k)))
    reads = defaultdict(list)                 # frame -> [(box, team, score)]
    for f, x1, y1, x2, y2, text, sc in json.load(open(cfg["ocr"])):
        team = to_team(text, roster)
        if team is not None:
            reads[int(f)].append(((x1, y1, x2, y2), team, sc))

    rob_trk = BallTracker(start_conf=0.3, max_missing=int(0.5 * fps), gate_sizes=0.8)
    ball_trk = BallTracker(start_conf=0.25, max_missing=15, new_gate_sizes=4.0)
    ident = appearance_names(cfg, roster, reads, cfg.get("gap_s", 3.0), fps) if cfg.get("emb") and not cfg.get("fill") else None
    if cfg.get("tracks", False) and cfg.get("emb"):
        ident = track_names(cfg, roster, reads, by, fps)
    if cfg.get("fill"):
        # robots followed through detector gaps by robot_fill.py (template
        # tracking between namings): 66-80% of frames per robot on E8 vs 24-52%
        ident = defaultdict(dict)
        for f, tm, x1, y1, x2, y2, src, sc in np.load(cfg["fill"]):
            ident[int(f)][int(tm)] = (float(x1), float(y1), float(x2), float(y2))
    votes = defaultdict(Counter)
    colour = defaultdict(Counter)
    last = {}                                 # team -> (box, t)
    flights = []                              # every shot, for audit.py
    past = defaultdict(lambda: deque(maxlen=240))  # team -> recent (t, box), 4 s
    hist = []
    balls = {}
    launches = []
    hubs = {a: tuple(v) for a, v in cfg["hubs"].items()}
    zones = {a: (x - w / 2, y - h, x + w * 1.5, y + h) for a, (x, y, w, h) in hubs.items()}
    named_by = Counter()
    seen = Counter()                          # team -> frames it was placed

    for f in range(n):
        t = f / fps
        visible = {}
        if ident is not None:
            for tm, b in ident.get(f, {}).items():
                last[tm] = (b, t)
                past[tm].append((t, b))
                visible[tm] = b
                named_by["appearance"] += 1
        else:
            visible = name_by_tracks(f, t, by, rob_trk, reads, votes, colour, roster, last, named_by)
        seen.update(visible.keys())
        for tm, (b, ts) in last.items():
            hist.append((f, tm, *b, tm in visible))

        for tid, b in ball_trk.update([(b, c) for b, c, k in by[f] if k == 0]).items():
            p = _c(b)
            tr = balls.get(tid)
            if tr is None:
                balls[tid] = {"t0": t, "pts": [(t, p)], "d": [b[2] - b[0]], "done": False,
                              "start_in": any(inside(z, p) for z in zones.values())}
                continue
            tr["pts"].append((t, p))
            tr["d"].append(b[2] - b[0])
            if tr["done"] or tr["start_in"]:
                continue
            for a, z in zones.items():
                if inside(z, p):
                    # A shot is lobbed ABOVE the hub and drops in. Balls rolling
                    # or bouncing beside it start inside a robot parked there
                    # (E1: 5940 against the red hub took 49% of red's shots,
                    # mostly loose balls by eye) and never get above its top.
                    hx, hy, hw, hh = hubs[a]
                    if cfg.get("apex", False) and min(q[1][1] for q in tr["pts"]) > hy - 0.5 * hh:
                        continue
                    tr["done"] = True
                    if cfg.get("trim", True):
                        i0 = launch_index(tr["pts"], float(np.median(tr["d"])))
                        if i0 is None:
                            break
                        tr["pts"], tr["t0"] = tr["pts"][i0:], tr["pts"][i0][0]
                    p0 = tr["pts"][0][1]
                    # a ball that starts in an OPPOSING robot (a hopper parked
                    # beside the other hub: E8 88 s, 4065 at the red hub) is
                    # not a shot at this hub
                    other = any(roster[tm] != a and t - ts <= 0.1
                                and inside(grow(b0, 0.1), p0)
                                for tm, (b0, ts) in last.items())
                    if len(tr["pts"]) >= 6 and not other:
                        # robots where they were at the LAUNCH, not now: the
                        # flight took up to 1-2 s and robots drive on
                        who = trace_back(tr["pts"], a, roster, as_of(past, tr["pts"][0][0]))
                        if who is None:
                            who = trace_arc(tr["pts"], float(np.median(tr["d"])), a, roster, past)
                        if who is not None:
                            t0 = tr["t0"]
                            # how many of the shooting alliance were placed
                            # within 0.5 s of the launch (cfg "full_view")
                            nv = sum(1 for tm, q in past.items() if roster[tm] == a
                                     and q and any(abs(tq - t0) <= 0.5 for tq, _ in q))
                            launches.append([t0, who[0], who[1], who[2], a, nv])
                        flights.append([round(tr["t0"], 3), a, who[0] if who else None,
                                        [[round(pt[0], 3), round(pt[1][0]), round(pt[1][1])] for pt in tr["pts"][:20]]])
                    break
        if f % 600 == 0:
            for tid in [k for k, v in balls.items() if t - v["pts"][-1][0] > 1.0]:
                del balls[tid]

    # makes, credited to launches heading at that hub
    col = json.load(open(cfg["colour"]))
    makes, prev = [], {"red": 0, "blue": 0}
    for t, red, blue in col["timeline"]:
        for a, v in (("red", red), ("blue", blue)):
            makes += [(t, a)] * max(0, v - prev[a])
            prev[a] = max(prev[a], v)
    renamed = Counter()
    for l in (launches if rename else []):
        f0 = int(round(l[0] * fps))
        vote = Counter()
        for f in range(f0 - int(0.5 * fps), f0 + int(0.5 * fps) + 1):
            for box, team, sc in reads.get(f, []):
                if roster[team] == l[4] and inside(grow(box, 0.15), l[3]):
                    vote[team] += sc
        if vote:
            team = vote.most_common(1)[0][0]
            renamed["confirmed" if team == l[1] else "renamed"] += 1
            l[1] = team
        else:
            renamed["no_read"] += 1
    launches.sort(key=lambda l: l[0])
    lt = np.array([l[0] for l in launches])
    credit, unattributed = defaultdict(float), Counter()
    for t, a in makes:
        lo, hi = np.searchsorted(lt, t - window[1]), np.searchsorted(lt, t - window[0])
        cands = [launches[i][1] for i in range(lo, hi) if launches[i][4] == a]
        if not cands:
            unattributed[a] += 1
            continue
        for team in cands:
            credit[team] += 1.0 / len(cands)
    # The answer: each robot's share of its alliance's shots, times the
    # alliance's makes. Splitting each make among the shots just before it
    # (`credit`) was no better than an equal split against division fuel OPR
    # (10.5% vs 10.4% mean share error over E8 + E1); shot share was 6.9%.
    nmake = {a: sum(1 for _, x in makes if x == a) for a in ("blue", "red")}
    shots = Counter(l[1] for l in launches)
    if cfg.get("full_view"):
        # Shares only from launches with all three of the alliance placed
        # around them: a robot that is often hidden is then not short of
        # shots just for being hidden.
        shots = Counter(l[1] for l in launches if l[5] >= 3)
    # A shot can only be credited to a robot that is placed at the launch, so
    # a robot placed in fewer frames loses shots for being hidden, not for
    # shooting less (E1: 868 placed in 4% of frames before robot_fill).
    # vis_norm = a divides its shots by (fraction of frames placed) ** a.
    frac = {tm: seen[tm] / n for tm in roster}
    a_vis = cfg.get("vis_norm", 0)
    if a_vis:
        shots = Counter({tm: v / max(frac[tm], 0.05) ** a_vis for tm, v in shots.items()})
    makes_by = {}
    for a in ("blue", "red"):
        tot = sum(v for tm, v in shots.items() if roster[tm] == a)
        for tm in roster_of(roster, a):
            makes_by[str(tm)] = round(nmake[a] * shots.get(tm, 0) / tot, 1) if tot else None
    res = {"makes_by_robot": makes_by, "shots_by_robot": {str(k): v for k, v in shots.items()},
           "makes": nmake,
           "credit": {str(k): round(v, 1) for k, v in sorted(credit.items(), key=lambda kv: (roster[kv[0]], kv[0]))},
           "unattributed": dict(unattributed), "launches": len(launches), "full_view_launches": sum(1 for l in launches if l[5] >= 3),
           "how": dict(Counter(l[2] for l in launches)), "named": dict(named_by), "placed": {str(k): round(v, 3) for k, v in frac.items()}, "launch_names": dict(renamed)}
    if out:
        np.save(out.replace(".json", "_slots.npy"), np.array(hist, dtype=np.float32))
        json.dump({"res": res, "launches": [(round(l[0], 3), l[1], l[2], [round(l[3][0]), round(l[3][1])])
                                            for l in launches], "flights": flights}, open(out, "w"))
    return res


def launch_index(pts, d, ahead=6):
    """Where a ball track starts moving: the first point from which it goes a
    ball's width in the next 0.1 s; None if it never does. 17-18% of the shots
    named on E1/E5 and 32-38% of the unnamed began on a ball lying still (on
    the floor, in a hopper) whose track later jumped to one in flight, so the
    shooter was looked up at the wrong time and place."""
    for i in range(len(pts) - ahead):
        if math.dist(pts[i][1], pts[i + ahead][1]) >= d:
            return i
    return None


def as_of(past, t0, keep_s=1.5):
    """{team: (box, time)} as last seen at or before t0, within keep_s."""
    out = {}
    for tm, q in past.items():
        for ts, b in reversed(q):
            if ts <= t0 + 1e-6:
                if t0 - ts <= keep_s:
                    out[tm] = (b, ts)
                break
    return out


def trace_arc(pts, d, alliance, roster, past, back_s=1.5, ball_m=0.15, bottom=690):
    """Who shot a ball first seen in mid-air (70% of E8's flights into a hub
    were picked up near the apex against the crowd, where a straight-line
    trace goes sideways and finds nobody).

    Fit the arc -- x linear in time, y with gravity, g in pixels from the
    ball's own size (9.8 m/s^2 * d px / 0.15 m) -- run it backwards, and
    ask at each step which alliance robot was THERE THEN."""
    t = np.array([q[0] for q in pts]) - pts[0][0]
    if len(t) < 6 or t[-1] < 0.1:
        return None
    x = np.array([q[1][0] for q in pts]); y = np.array([q[1][1] for q in pts])
    g = 9.8 * d / ball_m
    A = np.stack([np.ones_like(t), t], 1)
    (x0, vx), _, _, _ = np.linalg.lstsq(A, x, rcond=None)
    (y0, vy), _, _, _ = np.linalg.lstsq(A, y - 0.5 * g * t ** 2, rcond=None)
    # a ball rising out of a robot moves UP the image as time runs forward,
    # so running back it must come down: no descent, no launch to find
    for i in range(1, int(back_s * 60) + 1):
        s = -i / 60
        q = (x0 + vx * s, y0 + vy * s + 0.5 * g * s * s)
        if q[1] > bottom or not 0 <= q[0] <= 1920:
            return None
        if i % 2:
            continue
        here = as_of(past, pts[0][0] + s, keep_s=0.25)
        hits = [(math.dist(_c(b), q), tm) for tm, (b, _) in here.items()
                if roster[tm] == alliance and inside(grow(b, 0.2), q)]
        if hits:
            return min(hits)[1], "arc", q
    return None


def trace_back(pts, alliance, roster, last, back_s=1.0, keep_s=1.5):
    """Who shot a ball that reached `alliance`'s hub.

    Walk the flight back from where it was first seen, along its first
    frames' velocity, for up to `back_s`; the first robot of that alliance
    (seen, or last seen within `keep_s`) whose grown box the path enters
    shot it. Failing that, the alliance robot nearest the backward path,
    if within one robot-width of it."""
    t0, p0 = pts[0]
    k = min(len(pts) - 1, 6)
    t1, p1 = pts[k]
    v = ((p1[0] - p0[0]) / (t1 - t0), (p1[1] - p0[1]) / (t1 - t0))
    # A robot seen now beats one remembered where it last was: on Einstein 1
    # 2046's 1.5 s-old position covered the spot 2910 (bumper legible) was
    # shooting from, the nearer centre won, and 2046 got 2910's shots.
    cands = [(tm, b, t0 - ts > 0.1) for tm, (b, ts) in last.items()
             if roster[tm] == alliance and t0 - ts <= keep_s]
    if not cands:
        return None
    for i in range(0, int(back_s * 60) + 1):
        q = (p0[0] - v[0] * i / 60, p0[1] - v[1] * i / 60)
        hits = [(stale, math.dist(_c(b), q), tm) for tm, b, stale in cands if inside(grow(b, 0.3), q)]
        if hits:
            return min(hits)[2], ("at_start" if i == 0 else "traced"), q
    best = None
    for tm, b, _ in cands:
        c = _c(b)
        for i in range(0, int(back_s * 60) + 1, 3):
            q = (p0[0] - v[0] * i / 60, p0[1] - v[1] * i / 60)
            d = math.dist(c, q)
            if best is None or d < best[0]:
                best = (d, tm, b)
    if best and best[0] <= (best[2][2] - best[2][0]):
        return best[1], "near_path", _c(best[2])
    return None


def track_names(cfg, roster, reads, by, fps, min_crops=3):
    """frame -> {team: box}, naming whole robot TRACKS instead of frames.

    Per-frame naming flickered between teammates on one robot (E1 40.3 s
    vs 40.4 s: the robot shooting beside the blue hub was 2910, then 2046),
    which split its shots between them. Robots are tracked by position over
    every frame; each track's name is the sum over its crops of the
    classifier's log-probability within its alliance (bumper colour, by
    majority over its detections). Tracks are named most-evidence first, and
    a team already held by a track overlapping in time goes to the next best."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import normalize
    X = normalize(np.load(cfg["emb"]))
    M = np.load(cfg["emb"].replace(".npy", "_meta.npy"))
    key = {(int(r[0]), round(float(r[1]))): i for i, r in enumerate(M)}
    lab = {}
    for f, items in reads.items():
        for box, team, sc in items:
            i = key.get((f, round(box[0])))
            if i is not None:
                lab.setdefault(i, Counter())[team] += sc
    idx = np.array(sorted(lab))
    y = np.array([lab[i].most_common(1)[0][0] for i in idx])
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(X[idx], y)
    P = clf.predict_proba(X)
    teams = [int(t) for t in clf.classes_]
    trk = BallTracker(start_conf=0.3, max_missing=int(0.5 * fps), gate_sizes=0.8)
    boxes = defaultdict(dict)                 # tid -> {f: box}
    col = defaultdict(Counter)
    ev = defaultdict(lambda: np.zeros(len(teams)))
    ncrop = Counter()
    for f in range(len(by)):
        rd = [(b, c) for b, c, k in by[f] if k > 0]
        cls = {tuple(b): k for b, c, k in by[f] if k > 0}
        for tid, b in trk.update(rd).items():
            boxes[tid][f] = tuple(b)
            k = cls.get(tuple(b))
            if k:
                col[tid]["blue" if k == 1 else "red"] += 1
            i = key.get((f, round(b[0])))
            if i is not None:
                ev[tid] += np.log(P[i] + 1e-6); ncrop[tid] += 1
    order = []
    for tid in boxes:
        if ncrop[tid] < min_crops or not col[tid]:
            continue
        al = col[tid].most_common(1)[0][0]
        ok = [j for j, t in enumerate(teams) if roster[t] == al]
        sc = sorted(((ev[tid][j], teams[j]) for j in ok), reverse=True)
        margin = sc[0][0] - sc[1][0] if len(sc) > 1 else 99
        order.append((margin, tid, [t for _, t in sc]))
    held = defaultdict(set)                   # team -> frames taken
    out = defaultdict(dict)
    for margin, tid, prefs in sorted(order, reverse=True):
        fs = set(boxes[tid])
        for team in prefs:
            if len(fs & held[team]) <= 0.1 * len(fs):
                held[team] |= fs
                for f in fs:
                    out[f][team] = boxes[tid][f]
                break
    return dict(out)


def roster_of(roster, al):
    """The alliance's teams, whichever way the roster is given."""
    if isinstance(roster, dict) and al in roster:
        return [int(t) for t in roster[al]]
    return sorted(int(t) for t, a in roster.items() if a == al)


def appearance_names(cfg, roster, reads, gap_s=3.0, fps=60.0, hold=True):
    """frame -> {team: box}: every robot detection named by a classifier on
    ResNet-18 embeddings, trained on this match's own bumper reads (97.3%
    within-alliance on 10 s blocks held out, E8). One box per team a frame:
    the most confident assignment wins (Hungarian on log-probability)."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import normalize
    X = normalize(np.load(cfg["emb"]))
    M = np.load(cfg["emb"].replace(".npy", "_meta.npy"))
    key = {(int(r[0]), round(float(r[1]))): i for i, r in enumerate(M)}
    lab = {}
    for f, items in reads.items():
        for box, team, sc in items:
            i = key.get((f, round(box[0])))
            if i is not None:
                lab.setdefault(i, Counter())[team] += sc
    idx = np.array(sorted(lab))
    y = np.array([lab[i].most_common(1)[0][0] for i in idx])
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(X[idx], y)
    P = clf.predict_proba(X)
    teams = [int(t) for t in clf.classes_]
    out = defaultdict(dict)
    frames = defaultdict(list)
    for i, r in enumerate(M):
        frames[int(r[0])].append(i)
    # Each box chooses only among its own alliance (the bumper colour is the
    # detector's class), and a team the bumper reads almost never saw is
    # named by elimination: E1's 868 had 13 reads against 151-267 for the
    # others, the classifier called it 2046/2910 every time (0 of 13), and
    # 868 was credited nothing.
    for al, k in (("blue", 1), ("red", 2)):
        ts = roster_of(roster, al)
        col = [teams.index(t) if t in teams else None for t in ts]
        for f, ii in frames.items():
            ii = [i for i in ii if int(M[i, 5]) == k]
            if not ii:
                continue
            Q = np.array([[P[i, c] if c is not None else 0.0 for c in col] for i in ii])
            Q = Q / np.maximum(Q.sum(1, keepdims=True), 1e-9)
            r, c = linear_sum_assignment(-np.log(Q + 1e-6))
            sure = {a: b for a, b in zip(r, c) if Q[a, b] >= 0.5}
            for a, b in zip(r, c):
                ok = a in sure
                # elimination: every other team of the alliance is named with
                # confidence in this frame, so this box is the one left over
                if not ok and len(ts) - 1 == sum(1 for x in sure if x != a):
                    ok = True
                if ok:
                    m = M[ii[a]]
                    out[f][ts[b]] = (float(m[1]), float(m[2]), float(m[3]), float(m[4]))
    if not hold:
        return dict(out)
    # hold each name for the two frames until the next embedded frame
    full = defaultdict(dict)
    for f, d in out.items():
        for k in range(3):
            full[f + k].update(d)
    # Fill the gaps: robots were named in only 24-52% of frames (the detector
    # finds ~2.5 of 6 a frame), and most shots with no shooter started where
    # no robot had been found. A robot seen at A and again at B, up to
    # gap_s apart and not far moved, was on the line between.
    by_team = defaultdict(list)
    for f in sorted(out):
        for tm, b in out[f].items():
            by_team[tm].append((f, b))
    for tm, seq in by_team.items():
        for (fa, ba), (fb, bb) in zip(seq, seq[1:]):
            if not 3 < fb - fa <= gap_s * fps:
                continue
            if math.dist(_c(ba), _c(bb)) > 3 * (ba[2] - ba[0]):
                continue
            for f in range(fa + 3, fb):
                if tm in full.get(f, {}):
                    continue
                u = (f - fa) / (fb - fa)
                full[f][tm] = tuple(ba[i] + u * (bb[i] - ba[i]) for i in range(4))
    return dict(full)


def name_by_tracks(f, t, by, rob_trk, reads, votes, colour, roster, last, named_by):
    """The earlier naming: tracks, OCR votes, elimination."""
    rdets = [(b, c) for b, c, k in by[f] if k > 0]
    got = rob_trk.update(rdets)
    cls_of = {tuple(b): k for b, c, k in by[f] if k > 0}
    for tid, b in got.items():
        k = cls_of.get(tuple(b))
        if k:
            colour[tid]["blue" if k == 1 else "red"] += 1
    for box, team, sc in reads.get(f, []):
        for tid, b in got.items():
            if max(abs(b[i] - box[i]) for i in range(4)) < 2:
                votes[tid][team] += sc
    claims = sorted(((v.most_common(1)[0][1], tid, v.most_common(1)[0][0])
                     for tid, v in votes.items() if tid in got and v), reverse=True)
    names, taken = {}, set()
    for _, tid, team in claims:
        if team not in taken:
            names[tid] = (team, "read")
            taken.add(team)
    for tid, b in got.items():
        if tid in names:
            continue
        al = colour[tid].most_common(1)[0][0] if colour[tid] else None
        free = [tm for tm in roster if tm not in taken and tm in last
                and (al is None or roster[tm] == al)]
        if not free:
            continue
        dist, tm = min((math.dist(_c(last[tm][0]), _c(b)), tm) for tm in free)
        if dist < 1.5 * (b[2] - b[0]) + 200 * (t - last[tm][1]):
            names[tid] = (tm, "eliminated")
            taken.add(tm)
    for tid, (tm, how) in names.items():
        last[tm] = (got[tid], t)
        named_by[how] += 1
    return {tm: got[tid] for tid, (tm, _) in names.items()}


def robot_at(p, t, last):
    best = None
    for tm, (b, ts) in last.items():
        if t - ts <= RECENT_S and inside(grow(b, 0.3), p):
            dd = math.dist(_c(b), p)
            if best is None or dd < best[0]:
                best = (dd, tm, _c(b))
    return best


def judge(tr, t, p, last, hub_boxes, launches):
    dt = t - tr["t0"]
    if tr["at"] is not None:
        _, tm, rc0 = tr["at"]
        b, _ = last[tm]
        w = max(b[2] - b[0], 1.0)
        if dt > 0.4:
            tr["done"] = True
            return
        rc = _c(b)
        own = (p[0] - tr["p0"][0], p[1] - tr["p0"][1])
        rel = (own[0] - (rc[0] - rc0[0]), own[1] - (rc[1] - rc0[1]))
        if (math.hypot(*own) >= w and math.hypot(*rel) >= w and own[1] < 0
                and not inside(grow(b, 0.3), p)):
            tr["done"] = True
            v = (own[0] / max(dt, 1e-3), own[1] / max(dt, 1e-3))
            launches.append((tr["t0"], tm, "from_robot", tr["p0"], v))
        return
    if dt < 0.1:
        return
    tr["done"] = True
    if any(inside(hb, tr["p0"]) for hb in hub_boxes.values()):
        return
    (ta, pa), (tb, pb) = tr["pts"][0], tr["pts"][-1]
    v = ((pb[0] - pa[0]) / (tb - ta), (pb[1] - pa[1]) / (tb - ta))
    if math.hypot(*v) < 300:
        return
    for k in range(1, 37):
        back = k / 60.0
        q = (pa[0] - v[0] * back, pa[1] - v[1] * back)
        hit = robot_at(q, ta, last)
        if hit is not None:
            launches.append((ta - back, hit[1], "traced", q, v))
            return


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    print(json.dumps(run(cfg, sys.argv[2] if len(sys.argv) > 2 else None), indent=1))
