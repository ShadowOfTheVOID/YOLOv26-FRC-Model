"""Annotated review video: robot names, each shot flashed with its shooter, a
running tally of shots per robot. With no per-robot answer key this is how a
person checks a match: pause on a green "shot" and see whether the named
robot fired it.

    python review_clip.py VIDEO CFG.json ATTR.json OUT.mp4 [t0 t1]

ATTR.json is attribute.py's output (its _slots.npy beside it). The tally is
shots seen; makes per robot are each robot's share of them times the
alliance total, as scout_match.py prints.
"""
import json, subprocess, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np


def render(video, cfg, attr, out, t0=0.0, t1=None):
    roster = {int(t): a for a, ts in cfg["roster"].items() for t in ts}
    order = [int(t) for a in ("blue", "red") for t in cfg["roster"][a]]
    A = json.load(open(attr)); H = np.load(str(attr).replace(".json", "_slots.npy"))
    L = sorted(A["launches"])
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS)
    t1 = t1 or cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    tmp = str(out) + ".tmp.mp4"
    w = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps / 2, (1280, 720))
    byf = defaultdict(list)
    for r in H:
        byf[int(r[0])].append(r)
    f = int(t0 * fps)
    while f < t1 * fps:
        ok, img = cap.read()
        if not ok:
            break
        if f % 2 == 0:
            t = f / fps
            for _, tm, x1, y1, x2, y2, seen in byf.get(f, []):
                tm = int(tm); c = (0, 0, 255) if roster[tm] == "red" else (255, 140, 0)
                if not seen:
                    continue
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 3)
                cv2.putText(img, str(tm), (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, 3, cv2.LINE_AA)
            tally = defaultdict(int)
            for lt0, tm, how, (px, py) in L:
                if lt0 <= t:
                    tally[tm] += 1
                if lt0 <= t <= lt0 + 0.6:
                    cv2.circle(img, (px, py), 16, (0, 255, 0), 3)
                    cv2.putText(img, f"shot {tm}", (px + 18, py), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.rectangle(img, (10, 720), (430, 1070), (0, 0, 0), -1)
            cv2.putText(img, "shots seen (experimental)", (20, 755), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            for i, tm in enumerate(order):
                c = (0, 0, 255) if roster[tm] == "red" else (255, 140, 0)
                cv2.putText(img, f"{tm:>5}  {tally[tm]:5d}", (30, 805 + 42 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, 2, cv2.LINE_AA)
            w.write(cv2.resize(img, (1280, 720)))
        f += 1
    w.release()
    # mp4v plays in few browsers or phones; re-encode to H.264 where ffmpeg is
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "26",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)], check=True)
        Path(tmp).unlink()
    except (OSError, subprocess.CalledProcessError):
        Path(tmp).replace(out)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    render(a[0], json.load(open(a[1])), a[2], a[3], *(float(x) for x in a[4:6]))
    print("written", a[3])
