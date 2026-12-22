"""Per-robot makes for one match video, every step in one command.

    python scout_match.py VIDEO [--weights scout_relabel.pt]

Nothing else is needed on an Einstein-style broadcast: the hubs are found by
template matching (hubs.jpg shows where) and the teams from the bumpers.

    python scout_match.py VIDEO --preview      # frame.jpg with a grid, to read the hub boxes off

--hub-blue/--hub-red x,y,w,h override the found hubs. Hub boxes are x,y,w,h of each hub's top (the funnel) in the 1920x1080 frame,
as in e8.json. The six teams are read off the bumpers and the match found
on TBA (guess_teams.py); --match KEY or --blue/--red override that. Each step's output is cached in --work (default VIDEO's stem), so a
rerun only redoes what is missing.

Needs a broadcast where bumper numbers are readable: robots are named from
them. Einstein's overhead camera works (robots ~150 px); Central Valley's
wide shot (robots ~60 px, digits ~8 px) does not.

Steps and where the time goes on 4 CPU cores (E8, 3 min of 60 fps video):
detector ~30 min, bumper OCR ~5, embeddings ~5, colour counter ~3, robot
fill ~5, attribution ~1. On a GPU the detector is a few minutes.
"""
import argparse, json, os, subprocess, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

# Funnel-mouth outlines measured on E8, relative to each hub box's top-left;
# colour_e8.py shifted the same shapes for E1/E4/E5.
BLUE_POLY = [(0, 72), (15, 25), (55, 0), (175, 5), (200, 42), (193, 68), (145, 78)]
RED_POLY = [(0, 57), (10, 20), (48, 0), (153, 0), (178, 40), (188, 67), (68, 77)]


def tba(path):
    h = {"User-Agent": "tbavid"}
    if os.environ.get("TBA_AUTH_KEY"):
        h["X-TBA-Auth-Key"] = os.environ["TBA_AUTH_KEY"]
    return json.load(urllib.request.urlopen(urllib.request.Request(
        "https://www.thebluealliance.com/api/v3/" + path, headers=h)))


def step(out, cmd):
    if Path(out).exists():
        print(f"  have {out}")
        return
    print("  run", " ".join(str(c) for c in cmd[1:3]), "...", flush=True)
    subprocess.run([sys.executable, "-I", *map(str, cmd)], check=True)


def find_hubs(video, out_jpg):
    """Hub boxes by template matching against Einstein 8's hubs (hub_*.png:
    the funnel with 20/40/90 px of context left-right/above/below), median of
    five frames, each hub searched in its half of the picture. On E1/E4/E5/E8
    against hand-set boxes: 7 of 8 within 1 px; E1's red hub 6 px off, and by
    eye the found box (scaled 1.04: E1's camera is a little closer) fits the
    hood better than the hand-set one. Counting tolerates +-10 px. Scores 0.71-0.97 there; below 0.5 it is
    probably another broadcast's camera and the boxes are refused."""
    import cv2, numpy as np
    here = Path(__file__).resolve().parent
    cap = cv2.VideoCapture(str(video)); ims = []
    for t in (20, 50, 80, 110, 140):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = cap.read()
        if ok:
            ims.append(im)
    sizes = {"blue": (200, 78), "red": (188, 77)}
    found = {}
    for a, (w, h) in sizes.items():
        tpl = cv2.imread(str(here / f"hub_{a}.png"), cv2.IMREAD_GRAYSCALE)
        votes = []
        for im in ims:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            off = 0 if a == "blue" else g.shape[1] // 2
            half = g[:g.shape[0] * 5 // 9, off:off + g.shape[1] // 2]
            best = None
            for s in np.arange(0.9, 1.101, 0.02):
                r = cv2.matchTemplate(half, cv2.resize(tpl, None, fx=s, fy=s), cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(r)
                if best is None or mx > best[0]:
                    best = (mx, s, loc)
            mx, s, (lx, ly) = best
            votes.append((lx + off + 20 * s, ly + 40 * s, w * s, h * s, mx))
        v = np.median(np.array(votes), axis=0)
        found[a] = ([int(round(q)) for q in v[:4]], float(v[4]))
    im = ims[0].copy()
    for a, ((x, y, w, h), sc) in found.items():
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0) if a == "blue" else (0, 0, 255), 2)
        cv2.putText(im, f"{a} {sc:.2f}", (x, y - 6), 0, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(out_jpg), im)
    return found


HISTORY_SD = 0.55


def share_range(launches, roster, n=1000, seed=0, unseen=None, prior=None):
    """10th-90th percentile of each robot's share of its alliance's shots,
    resampling the seen shots with replacement.

    With `unseen` ({alliance: count}) and `prior`, the unseen part is split by
    TBA history that may itself be off by HISTORY_SD per robot. That value is
    calibrated: hiding shots we had named, the range held the true split 29%
    of the time with history taken as exact, 76% at 0.5 and 87% at 0.7.
    Shots credited to the wrong robot are not in it."""
    import numpy as np
    rng = np.random.default_rng(seed)
    lo, hi = {}, {}
    for al in ("blue", "red"):
        ts = roster[al]
        who = np.array([l[1] for l in launches if l[1] in ts])
        if len(who) == 0:
            lo.update({t: 0.0 for t in ts}); hi.update({t: 0.0 for t in ts})
            continue
        draw = rng.choice(who, (n, len(who)))
        s = np.stack([(draw == t).mean(1) for t in ts], 1)
        u = (unseen or {}).get(al, 0)
        if u and any(t in (prior or {}) for t in ts):
            from prior import split_unseen
            h = split_unseen({t: 0 for t in ts}, 1, prior)
            h = np.array([h[t] for t in ts]) * np.exp(rng.normal(0, HISTORY_SD, (n, len(ts))))
            s = (len(who) * s + u * h / h.sum(1, keepdims=True)) / (len(who) + u)
        for k, t in enumerate(ts):
            lo[t], hi[t] = float(np.percentile(s[:, k], 10)), float(np.percentile(s[:, k], 90))
    return lo, hi


def box(s):
    v = [int(x) for x in s.split(",")]
    assert len(v) == 4, "hub box is x,y,w,h"
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--match", help="TBA match key, e.g. 2026cmptx_f1m8 (roster)")
    ap.add_argument("--blue", help="three team numbers, comma-separated")
    ap.add_argument("--red")
    ap.add_argument("--hub-blue", type=box)
    ap.add_argument("--hub-red", type=box)
    ap.add_argument("--weights", default="scout_relabel.pt")
    ap.add_argument("--work", help="folder for cached steps (default: VIDEO's stem)")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--review", action="store_true",
                    help="also write review.mp4: robot names and each shot with its shooter")
    a = ap.parse_args()
    import cv2, numpy as np

    video = Path(a.video).resolve()
    work = Path(a.work or video.stem).resolve(); work.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS)
    if a.preview:
        cap.set(cv2.CAP_PROP_POS_MSEC, 30_000); ok, im = cap.read()
        for x in range(0, im.shape[1], 100):
            cv2.line(im, (x, 0), (x, im.shape[0]), (0, 255, 255), 1)
            cv2.putText(im, str(x), (x + 2, 14), 0, 0.4, (0, 255, 255), 1)
        for y in range(0, im.shape[0], 50):
            cv2.line(im, (0, y), (im.shape[1], y), (0, 255, 255), 1)
            cv2.putText(im, str(y), (2, y - 2), 0, 0.4, (0, 255, 255), 1)
        cv2.imwrite(str(work / "frame.jpg"), im)
        print(work / "frame.jpg")
        return
    if not (a.hub_blue and a.hub_red):
        found = find_hubs(video, work / "hubs.jpg")
        for al, (b, sc) in found.items():
            print(f"  {al} hub found at {b} (match {sc:.2f}; check {work / 'hubs.jpg'})")
            if sc < 0.5:
                sys.exit(f"{al} hub not found with confidence: give --hub-blue/--hub-red (see --preview)")
        a.hub_blue = a.hub_blue or found["blue"][0]
        a.hub_red = a.hub_red or found["red"][0]
    p = {k: work / f for k, f in (("dets", "dets.npy"), ("ocr", "ocr.json"), ("emb", "emb.npy"),
                                  ("colour", "colour.json"), ("fill", "fill.npy"), ("cfg", "cfg.json"),
                                  ("out", "makes.json"))}
    step(p["dets"], [HERE / "cache_dets.py", a.weights, video, p["dets"]])
    step(p["ocr"], [HERE / "ocr_pass.py", p["dets"], video, p["ocr"], 15])
    step(p["emb"], [HERE / "embed.py", p["dets"], video, p["emb"], 3])
    if not p["colour"].exists():
        from tbavid.hubcount import setup_from_dict, count_recording
        d = np.load(p["dets"]); f = d[(d[:, 6] == 0) & (d[:, 5] > 0.5)]
        # Seed only (the counter learns one ball from its first 10 crossings),
        # but the outline's padding is sized from it too. The median detector
        # box of every confident ball came out 256-287 px on E1/E4/E5/E8,
        # near the hand-set 229-328; the balls near the hubs' height alone,
        # as disc area, gave 144 on E8 and red counted 652 against 553 hand-set
        # (581 on the scoreboard).
        ball = float(np.median((f[:, 3] - f[:, 1]) * (f[:, 4] - f[:, 2])))
        zones = [{"hub": h, "outline": [[b[0] + x, b[1] + y] for x, y in poly]}
                 for h, b, poly in (("blue", a.hub_blue, BLUE_POLY), ("red", a.hub_red, RED_POLY))]
        print(f"  run colour counter (ball seed {ball:.0f} px) ...", flush=True)
        r = count_recording(setup_from_dict({"cameras": [{"name": "bc", "source": str(video),
                                                          "ball_area": ball, "zones": zones}]}),
                            str(video), every=0.05)
        json.dump(r, open(p["colour"], "w"))
    if a.match:
        m = tba(f"match/{a.match}/simple")
        roster = {al: [int(t[3:]) for t in m["alliances"][al]["team_keys"]] for al in ("blue", "red")}
    elif a.blue and a.red:
        roster = {"blue": [int(t) for t in a.blue.split(",")], "red": [int(t) for t in a.red.split(",")]}
    else:
        # read off the bumpers and looked up on TBA: right on all four
        # Einstein videos, 809-1235 reads explained vs 563-776 for the next match
        from guess_teams import guess
        g = guess([r[5] for r in json.load(open(p["ocr"]))], json.load(open(p["colour"])))
        if g is None or g["fewest_reads"] < 3:
            sys.exit("could not tell the match from the bumpers: give --match or --blue/--red")
        roster = g["roster"]
        a.match = g["match"]
        print(f"  match {g['match']} (from bumper reads)" + (f", also possible: {g['ambiguous']}" if g["ambiguous"] else ""))
    print("roster", roster, f"{fps:.2f} fps")
    cfg = {"dets": str(p["dets"]), "fps": fps, "hubs": {"blue": a.hub_blue, "red": a.hub_red},
           "colour": str(p["colour"]), "ocr": str(p["ocr"]), "emb": str(p["emb"]), "roster": roster}
    json.dump(cfg, open(p["cfg"], "w"), indent=1)
    step(p["fill"], [HERE / "robot_fill.py", p["cfg"], video, p["fill"]])
    cfg["fill"] = str(p["fill"]); json.dump(cfg, open(p["cfg"], "w"), indent=1)
    p["out"].unlink(missing_ok=True)
    step(p["out"], [HERE / "attribute.py", p["cfg"], p["out"]])

    res = json.load(open(p["out"]))["res"]
    # Offline, the official hub count is known: use it for the alliance total
    # and the video only for each robot's share (the colour counter was 7.6%
    # off on the four Einstein matches).
    total, src = dict(res["makes"]), "colour counter"
    try:
        sb = tba(f"match/{a.match}")["score_breakdown"]
        total = {al: sb[al]["hubScore"]["totalCount"] for al in ("blue", "red")}
        src = f"official, TBA {a.match}"
        print(f"\ncolour counter blue {res['makes']['blue']} red {res['makes']['red']} vs official "
              f"{total['blue']} / {total['red']}")
    except Exception:
        pass
    print(f"\nalliance makes ({src}): blue {total['blue']}  red {total['red']}")
    full = json.load(open(p["out"]))
    # About half the shots reaching a hub cannot be traced to a robot. They
    # are split by what each team usually scores (TBA, earlier matches only).
    # hide_test.py: hiding shots we had named, this gave back the split to
    # 4.9% against 7.8% for splitting them like the seen ones.
    unseen = {al: sum(1 for x in full["flights"] if x[1] == al and x[2] is None) for al in ("blue", "red")}
    usual = {}
    if a.match:
        from prior import priors, split_unseen
        try:
            usual = priors(a.match, roster, tba)
        except Exception as e:
            print(f"  no TBA history ({e}); unseen shots split like the seen ones")
    lo, hi = share_range(full["launches"], roster, unseen=unseen, prior=usual)
    out, seen_only = {}, {}
    print("                 estimate   (80% range)   video only   shots seen   usual/match")
    for al in ("blue", "red"):
        seen = {t: sum(1 for l in full["launches"] if l[1] == t) for t in roster[al]}
        n = sum(seen.values())
        if usual:
            share = split_unseen(seen, unseen[al], usual)
        else:
            share = {t: seen[t] / n if n else 0 for t in seen}
        for t in roster[al]:
            out[t] = share[t] * total[al]
            seen_only[t] = seen[t] / n * total[al] if n else 0
            r = f"{lo[t] * total[al]:.0f}-{hi[t] * total[al]:.0f}"
            print(f"  {al:4} {t:>5}  makes {out[t]:6.0f}   {r:>11}   {seen_only[t]:10.0f}   {seen[t]:10}   "
                  + (f"{usual[t]:11.0f}" if t in usual else "          -"))
        print(f"       {unseen[al]} of {unseen[al] + n} {al} shots had no visible shooter"
              + (": split by TBA history" if usual else ""))
    al_of = {t: al for al in ("blue", "red") for t in roster[al]}
    json.dump({"match": a.match, "roster": roster, "alliance_makes": total, "source": src,
               "makes_by_robot": {str(t): round(v, 1) for t, v in out.items()},
               "makes_80pct": {str(t): [round(lo[t] * total[al_of[t]]), round(hi[t] * total[al_of[t]])] for t in out},
               "makes_video_only": {str(t): round(v, 1) for t, v in seen_only.items()},
               "usual_per_match": {str(t): round(v, 1) for t, v in usual.items()},
               "shots_without_shooter": unseen, "placed": res["placed"]},
              open(work / "scouting.json", "w"), indent=1)
    print(work / "scouting.json")
    if a.review:
        from review_clip import render
        print("  writing review video ...", flush=True)
        print(render(video, cfg, p["out"], work / "review.mp4"))


if __name__ == "__main__":
    main()
