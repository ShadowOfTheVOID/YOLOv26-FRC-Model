"""Colour hub counter over a whole recording: the per-hub make timeline."""
import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tbavid.hubcount import setup_from_dict, count_recording
def shift(poly, dx, dy):
    p = [int(v) for v in poly.split(",")]
    return [[p[i] + dx, p[i + 1] + dy] for i in range(0, len(p), 2)]
blue = "385,262,400,215,440,190,560,195,585,232,578,258,530,268"
red = "1352,262,1362,225,1400,205,1505,205,1530,245,1540,272,1420,282"
# argv: video out dx dy ball_area [red_dx red_dy] -- E1's hubs sit at different offsets
dx, dy = int(sys.argv[3]), int(sys.argv[4])
rdx, rdy = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (dx, dy)
setup = setup_from_dict({"cameras": [{"name": "bc", "source": sys.argv[1], "ball_area": float(sys.argv[5]),
    "zones": [{"hub": "blue", "outline": shift(blue, dx, dy)}, {"hub": "red", "outline": shift(red, rdx, rdy)}]}]})
r = count_recording(setup, sys.argv[1], every=0.05)
json.dump(r, open(sys.argv[2], "w"))
print(r["blue"], r["red"], r["speed"], "fps")
