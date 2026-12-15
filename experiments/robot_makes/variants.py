"""Score attribute.py variants on all four Einstein matches with evaluate.py.

usage: python variants.py [variant ...]   (run from the scratch dir holding the caches)
Each variant overrides cfg keys; results land in v_<variant>/.
"""
import json, subprocess, sys
from pathlib import Path
R = Path.cwd(); S = str(Path(__file__).with_name("attribute.py"))
M = ["e8", "e4", "e1", "e5"]
V = {"base": {"fill": None}, "gap0": {"gap_s": 0, "fill": None}, "fill": {"fill": "{m}_fill.npy"}, "apex": {"apex": True, "fill": None}, "tracks": {"tracks": True, "fill": None}, "vis05": {"vis_norm": 0.5}, "vis1": {"vis_norm": 1.0}, "fullview": {"full_view": True}, "filltracks": {"fill": "{m}_fill.npy", "tracks": True}}
for v in sys.argv[1:] or V:
    d = R / f"v_{v}"; d.mkdir(exist_ok=True); ps = []
    for m in M:
        c = json.load(open(R / f"{m}.json"))
        for k, x in V[v].items():
            c[k] = str(R / x.format(m=m)) if isinstance(x, str) else x
            if x is None: c.pop(k, None)
        json.dump(c, open(d / f"{m}.json", "w"))
        ps.append(subprocess.Popen([str(R / "venv/bin/python"), "-I", S, str(d / f"{m}.json"), str(d / f"{m}_{v}.json")],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in ps: p.wait()
    out = subprocess.run(["python3", str(Path(__file__).with_name("evaluate.py")), v] + [f"{m}.json" for m in M], cwd=d, capture_output=True, text=True)
    print(out.stdout.strip().splitlines()[-1] if out.stdout else out.stderr[-500:], flush=True)
