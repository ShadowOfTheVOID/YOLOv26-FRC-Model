"""Per-robot makes in simulation: known truth -> degraded detections -> tracker
-> tbavid.shooting.ShotCounter -> compare.

Why this exists. Per-robot shooting has no ground truth on real video: the
scoreboard gives alliance totals, never which robot scored. On 2026nhdur qm7
the scoreboard showed 74 balls in the first 30 s and `run.py shots` hub totals
saw 19, but nothing said whether the rules, the tracker or the detector lost
them. Here every ball's shooter and outcome is known, so each stage can be
degraded on its own.

What it is NOT. Synthetic. CLAUDE.md records twice where a synthetic test
passed while real frames failed. This tests the counting rules and the
trackers under controlled detection loss; it says nothing about how often the
real detector sees a 15 px ball against the crowd, and it does not model
robots hidden and re-numbered, crowd yellow, or flights blocked by robots.

The scene: a 1920x1080 broadcast-sized frame, two hubs, six robots (perfect
robot boxes -- every robot box checked by eye on qm7 was right). Each robot
drives, stops and fires volleys of 4-12 balls at 5-9 balls/s with a hidden
accuracy of 45-90%. Balls are 15 px, leave the shooter at ~1300 px/s, fly
0.7-1.1 s on an arc; a make vanishes into its hub, a miss lands beside it and
sits on the floor for 2 s. 25 floor balls add clutter. Detections are dropped
at random (`recall`), jittered 1.5 px, and tracked by:

  truth     the true ball ids: the counting rules' own ceiling
  distance  BallTracker exactly as `run.py shots` builds it (make_trackers)
  iou       a ByteTrack-like stand-in: constant-velocity prediction, linked
            by box overlap >= 0.2 -- the old `run.py shots` default

Measured (8 seeds x 60 s, 60 fps; "made" is the mean per-robot
|counted/true - 1|, "credited" the share of true makes given to the right
robot):

    tracker   recall   made   credited
    truth     0.9       8%      93%      the rules' own ceiling
    distance  0.9      13%      87%      (17% / 84% before the first-link gate)
    iou       0.9      24%      78%      and misses 2-3x too high
    distance  0.75     25%      74%
    distance  0.62     39%      61%      (0.62: the first detector's recall)
    distance  0.9      31%      69%      at 30 fps (22% credited before the gate)

Fast streams (10-14 balls/s), no floor fuel, or half the detections lost at
the apex each moved "made" by 0-1 points. Detector recall and frame rate move
it most.

    python3 experiments/sim_per_robot.py            # one run, then the sweep
    python3 experiments/sim_per_robot.py one
"""
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tbavid.shooting import ShotCounter, make_trackers   # noqa: E402

W, H = 1920, 1080
HUBS = {"blue": (560.0, 380.0, 140.0, 120.0), "red": (1220.0, 380.0, 140.0, 120.0)}
ROBOT_W, ROBOT_H = 110.0, 80.0
BALL = 15.0


class Robot:
    def __init__(self, rid, alliance, rng, acc, rate):
        self.rid, self.alliance, self.rng = rid, alliance, rng
        self.acc, self.rate = acc, rate
        self.xr = (100, 800) if alliance == "blue" else (1120, 1810)
        self.x = rng.uniform(*self.xr)
        self.y = rng.uniform(560, 960)
        self.tx, self.ty = self.x, self.y
        self.mode, self.until = "drive", rng.uniform(0.5, 3.0)
        self.left, self.next_shot = 0, 0.0

    def box(self):
        return (self.x - ROBOT_W / 2, self.y - ROBOT_H / 2, ROBOT_W, ROBOT_H)

    def step(self, t, dt, fire):
        r = self.rng
        if self.mode == "drive":
            dx, dy = self.tx - self.x, self.ty - self.y
            d = math.hypot(dx, dy)
            sp = 220 * dt
            if d < sp:
                self.tx, self.ty = r.uniform(*self.xr), r.uniform(560, 960)
            else:
                self.x += dx / d * sp
                self.y += dy / d * sp
            if t >= self.until:
                self.mode = "shoot"
                self.left = r.randint(4, 12)
                self.next_shot = t
        else:
            self.x += r.uniform(-20, 20) * dt      # creep while shooting
            if t >= self.next_shot and self.left > 0:
                fire(self, t)
                self.left -= 1
                self.next_shot = t + 1.0 / self.rate
            if self.left == 0:
                self.mode, self.until = "drive", t + r.uniform(1.5, 4.0)


class Flight:
    def __init__(self, bid, robot, t0, made, rng):
        self.bid, self.robot, self.t0, self.made = bid, robot.rid, t0, made
        self.x0 = robot.x + rng.uniform(-15, 15)
        self.y0 = robot.y - ROBOT_H / 2 - 4
        hx, hy, hw, hh = HUBS[robot.alliance]
        if made:
            self.x1, self.y1 = rng.uniform(hx + 15, hx + hw - 15), rng.uniform(hy + 15, hy + 50)
        else:   # off the rim, short or long: lands on the floor beside the hub
            left = rng.random() < 0.5
            self.x1 = hx - rng.uniform(20, 120) if left else hx + hw + rng.uniform(20, 120)
            self.y1 = rng.uniform(hy + hh + 20, hy + hh + 160)
        self.dur = rng.uniform(0.7, 1.1)
        self.apex = rng.uniform(150, 300)

    def pos(self, t):
        s = (t - self.t0) / self.dur
        if s <= 1:
            x = self.x0 + (self.x1 - self.x0) * s
            y = self.y0 + (self.y1 - self.y0) * s - self.apex * 4 * s * (1 - s)
            return x, y, "air", s
        if self.made:
            return None                         # inside the hub: hidden
        return self.x1, self.y1, "floor", s


def _iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


class IouTracker:
    """ByteTrack-like stand-in: constant-velocity prediction, link by box
    overlap (IoU >= 0.2), lost after `buffer` frames. Returns xywh."""

    def __init__(self, buffer=30, min_iou=0.2, start_conf=0.25):
        self.buffer, self.min_iou, self.start_conf = buffer, min_iou, start_conf
        self.tracks, self.next_id = {}, 1

    def update(self, dets):
        boxes = [(b[0], b[1], b[2] - b[0], b[3] - b[1]) for b, _ in dets]
        cand = []
        for tid, t in self.tracks.items():
            g = t["missing"] + 1
            p = (t["b"][0] + t["v"][0] * g, t["b"][1] + t["v"][1] * g, t["b"][2], t["b"][3])
            for j, b in enumerate(boxes):
                o = _iou(p, b)
                if o >= self.min_iou:
                    cand.append((-o, tid, j))
        out, ut, ud = {}, set(), set()
        for _, tid, j in sorted(cand):
            if tid in ut or j in ud:
                continue
            ut.add(tid)
            ud.add(j)
            t = self.tracks[tid]
            g = t["missing"] + 1
            v = ((boxes[j][0] - t["b"][0]) / g, (boxes[j][1] - t["b"][1]) / g)
            t["v"] = (0.6 * v[0] + 0.4 * t["v"][0], 0.6 * v[1] + 0.4 * t["v"][1])
            t["b"], t["missing"] = boxes[j], 0
            out[tid] = boxes[j]
        for tid in list(self.tracks):
            if tid not in ut:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.buffer:
                    del self.tracks[tid]
        for j, (_, cf) in enumerate(dets):
            if j in ud or cf < self.start_conf:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"b": boxes[j], "v": (0.0, 0.0), "missing": 0}
            out[tid] = boxes[j]
        return out


def run(seed, tracker="distance", recall=0.9, apex_recall=None, fps=60.0,
        rate=(5, 9), seconds=60.0, floor_balls=25, jitter=1.5):
    rng = random.Random(seed)
    robots = [Robot(i + 1, a, rng, rng.uniform(0.45, 0.9), rng.uniform(*rate))
              for i, a in enumerate(["blue"] * 3 + ["red"] * 3)]
    truth = {r.rid: {"shots": 0, "made": 0, "missed": 0} for r in robots}
    flights = []
    floor = [(rng.uniform(150, 1770), rng.uniform(600, 1000)) for _ in range(floor_balls)]

    def fire(robot, t):
        made = rng.random() < robot.acc
        flights.append(Flight(len(flights) + 1, robot, t, made, rng))
        truth[robot.rid]["shots"] += 1
        truth[robot.rid]["made" if made else "missed"] += 1

    sc = ShotCounter(HUBS, fps=fps)
    if tracker == "distance":
        trk, _ = make_trackers(fps)
    elif tracker == "iou":
        trk = IouTracker(buffer=int(0.5 * fps))
    dt = 1.0 / fps
    n = int(seconds * fps)
    for f in range(n):
        t = f * dt
        for r in robots:
            r.step(t, dt, fire)
        dets, true_id = [], []

        def add(x, y, tid):
            x += rng.gauss(0, jitter)
            y += rng.gauss(0, jitter)
            dets.append(((x - BALL / 2, y - BALL / 2, x + BALL / 2, y + BALL / 2),
                         rng.uniform(0.3, 0.9)))
            true_id.append(tid)

        for fl in flights:
            p = fl.pos(t)
            if p is None:
                continue
            x, y, where, s = p
            if where == "floor" and s > 1 + 2.0 / fl.dur:
                continue                        # picked up or rolled away
            rr = apex_recall if (apex_recall is not None and where == "air"
                                 and 0.3 < s < 0.7) else recall
            if rng.random() <= rr:
                add(x, y, fl.bid)
        for k, (x, y) in enumerate(floor):
            if rng.random() <= recall:
                add(x, y, 10 ** 6 + k)
        if tracker == "truth":
            balls = {tid: (b[0], b[1], b[2] - b[0], b[3] - b[1])
                     for (b, _), tid in zip(dets, true_id)}
        elif tracker == "distance":
            balls = {tid: (b[0], b[1], b[2] - b[0], b[3] - b[1])
                     for tid, b in trk.update(dets).items()}
        else:
            balls = trk.update(dets)
        sc.update(f, t, {r.rid: (r.alliance, r.box()) for r in robots}, balls)
    sc.flush(n, n * dt)
    return truth, sc


def score(truth, sc):
    rows = [(rid, tr, sc.per_robot.get(rid, {"shots": 0, "made": 0, "missed": 0}))
            for rid, tr in truth.items()]
    true_made = sum(tr["made"] for tr in truth.values())

    def err(key):
        e = [abs(g[key] - tr[key]) / tr[key] for _, tr, g in rows if tr[key]]
        return sum(e) / len(e)

    return {"hub": abs(sum(sc.hub_totals().values()) - true_made) / true_made,
            "made": err("made"), "shots": err("shots"), "missed": err("missed"),
            "credited": sum(g["made"] for _, _, g in rows) / true_made,
            "unattrib": sum(sc.unattributed.values()) / true_made,
            "rows": rows}


def summary(label, seeds=8, **kw):
    agg = defaultdict(list)
    for s in range(seeds):
        for k, v in score(*run(s, **kw)).items():
            if k != "rows":
                agg[k].append(v)
    m = {k: sum(v) / len(v) for k, v in agg.items()}
    print(f"{label:<40} made {m['made']:4.0%}  credited {m['credited']:4.0%}  "
          f"hub {m['hub']:4.0%}  (shots {m['shots']:4.0%}, missed {m['missed']:4.0%})",
          flush=True)
    return m


def main(which="all"):
    if which in ("one", "all"):
        truth, sc = run(0)
        print("seed 0, distance tracker, recall 0.9, 60 fps: true -> counted makes")
        for rid, tr, g in score(truth, sc)["rows"]:
            print(f"  robot {rid}: made {tr['made']:3d} -> {g['made']:3d}")
        print(f"  unattributed makes: {sum(sc.unattributed.values())}\n")
    if which in ("sweep", "all"):
        print("8 seeds x 60 s, 6 robots; per-robot mean |counted/true - 1|")
        for trk in ("truth", "distance", "iou"):
            for rec in (1.0, 0.9, 0.75, 0.62):
                summary(f"{trk:<8} recall {rec}", tracker=trk, recall=rec)
        summary("distance recall 0.9, 30 fps", recall=0.9, fps=30.0)
        summary("distance recall 0.9, apex recall 0.5", recall=0.9, apex_recall=0.5)
        summary("distance recall 0.9, streams 10-14/s", recall=0.9, rate=(10, 14))
        summary("distance recall 0.9, no floor fuel", recall=0.9, floor_balls=0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
