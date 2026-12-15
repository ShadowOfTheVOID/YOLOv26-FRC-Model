"""Per-robot makes for one match video, every step in one command.

    python scout_match.py VIDEO --match 2026cmptx_f1m8 \
        --hub-blue 386,190,200,78 --hub-red 1353,205,188,77 [--weights scout_relabel.pt]

    python scout_match.py VIDEO --preview      # frame.jpg with a grid, to read the hub boxes off

Hub boxes are x,y,w,h of each hub's top (the funnel) in the 1920x1080 frame,
as in e8.json. The roster comes from TBA (--match), or give --blue/--red
team lists. Each step's output is cached in --work (default VIDEO's stem), so a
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
        ap.error("--hub-blue and --hub-red are needed (see --preview)")
    if a.match:
        m = tba(f"match/{a.match}/simple")
        roster = {al: [int(t[3:]) for t in m["alliances"][al]["team_keys"]] for al in ("blue", "red")}
    elif a.blue and a.red:
        roster = {"blue": [int(t) for t in a.blue.split(",")], "red": [int(t) for t in a.red.split(",")]}
    else:
        ap.error("give --match or --blue and --red")
    print("roster", roster, f"{fps:.2f} fps")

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
    cfg = {"dets": str(p["dets"]), "fps": fps, "hubs": {"blue": a.hub_blue, "red": a.hub_red},
           "colour": str(p["colour"]), "ocr": str(p["ocr"]), "emb": str(p["emb"]), "roster": roster}
    json.dump(cfg, open(p["cfg"], "w"), indent=1)
    step(p["fill"], [HERE / "robot_fill.py", p["cfg"], video, p["fill"]])
    cfg["fill"] = str(p["fill"]); json.dump(cfg, open(p["cfg"], "w"), indent=1)
    p["out"].unlink(missing_ok=True)
    step(p["out"], [HERE / "attribute.py", p["cfg"], p["out"]])

    res = json.load(open(p["out"]))["res"]
    print(f"\nalliance makes (colour counter): blue {res['makes']['blue']}  red {res['makes']['red']}")
    for al in ("blue", "red"):
        for t in roster[al]:
            print(f"  {al:4} {t:>5}  makes {res['makes_by_robot'][str(t)] or 0:6.1f}   "
                  f"shots seen {res['shots_by_robot'].get(str(t), 0):4}   placed {res['placed'][str(t)]:.0%} of frames")
    print("A robot placed in few frames is undercounted: treat its number as a floor.")


if __name__ == "__main__":
    main()
