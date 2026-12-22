"""A yes/no page for measuring who-shot-it accuracy without a hand count.

    python check_clips.py OUT.html [--n 40] WORKDIR=VIDEO [WORKDIR=VIDEO ...]

WORKDIR is scout_match's folder. Clips are drawn at random, 60% shots traced
to a robot and 40% shots given to one by who_shot (at 60% or more), shuffled
and not marked, so the answers are not steered. The page works offline and
ends with accuracy for each kind plus a line of text to send back.
Only shots whose robot was in view at the launch can be asked about, so this
says nothing about shots by robots out of view.
"""
import base64, json, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prior import visibility, who_shot

W, H = 860, 540


def pick(work):
    cfg = json.load(open(work / "cfg.json")); d = json.load(open(work / "makes.json"))
    sc = json.load(open(work / "scouting.json")); S = np.load(work / "makes_slots.npy"); fps = cfg["fps"]
    box = {(int(r[1]), int(r[0])): r[2:6] for r in S if r[6]}
    out = []
    for al, ts in cfg["roster"].items():
        F = [x for x in d["flights"] if x[1] == al]
        named, un = [x for x in F if x[2]], [x for x in F if not x[2]]
        use = {t: sc["usual_per_match"].get(str(t), 100) + 1e-6 for t in ts}
        P = who_shot(named, un, ts, use, visibility(S, fps, un, ts))
        for x, team, kind in [(x, x[2], "traced") for x in named] + \
                             [(x, ts[p.argmax()], "guessed") for x, p in zip(un, P) if p.max() >= .6]:
            f = int(x[0] * fps)
            b = next((box[(team, g)] for g in range(f, f - 15, -1) if (team, g) in box), None)
            if b is not None:
                out.append({"t": x[0], "pts": x[3], "team": team, "al": al, "kind": kind, "box": [float(v) for v in b]})
    return out, fps, box


def clip(video, c, fps, box, path):
    cap = cv2.VideoCapture(str(video)); f0 = int(c["t"] * fps); a = max(0, f0 - int(.6 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    cx = (c["pts"][0][1] + (c["box"][0] + c["box"][2]) / 2) / 2; cy = (c["pts"][0][2] + (c["box"][1] + c["box"][3]) / 2) / 2
    x0, y0 = int(np.clip(cx - W / 2, 0, 1920 - W)), int(np.clip(cy - H / 2, 0, 1080 - H))
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "20",
                          "-i", "-", "-c:v", "libx264", "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                         stdin=subprocess.PIPE)
    b = c["box"]; ball = {int(round(q[0] * fps)): q for q in c["pts"]}
    col = (0, 0, 255) if c["al"] == "red" else (255, 140, 0)
    for f in range(a, f0 + int(.8 * fps)):
        ok, im = cap.read()
        if not ok:
            break
        b = box.get((c["team"], f), b)
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
        q = ball.get(f)
        if q:
            cv2.circle(im, (int(q[1]), int(q[2])), 16, (0, 255, 0), 2)
        p.stdin.write(im[y0:y0 + H, x0:x0 + W].tobytes())
    p.stdin.close(); p.wait()


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Who shot it?</title>
<style>body{font:18px system-ui;margin:0 auto;max-width:900px;padding:16px;background:#14171c;color:#eee}video{width:100%;border-radius:8px;background:#000}
button{font:600 20px system-ui;padding:16px 0;flex:1;border:0;border-radius:8px;color:#fff;background:#3a424e}#y{background:#1d7a43}#n{background:#a83232}
.r{display:flex;gap:10px;margin:12px 0}textarea{width:100%;height:90px;font:14px monospace}</style>
<div id=q><p><b id=i></b> Did the boxed robot, <b id=t></b>, shoot the ball circled in green?</p><video id=v autoplay muted loop playsinline controls></video>
<div class=r><button id=y>Yes</button><button id=n>No</button><button id=u>Can't tell</button></div><button id=b style="width:100%;padding:10px">Back</button></div>
<div id=d hidden><h2>Done</h2><p id=s></p><p>Copy this and send it to Claude:</p><textarea id=o readonly></textarea></div>
<script>const C=__DATA__,A=[];let k=0;const $=x=>document.getElementById(x);
function show(){if(k>=C.length)return end();$('i').textContent=(k+1)+' / '+C.length+'.';$('t').textContent=C[k].team;$('v').src='data:video/mp4;base64,'+C[k].v}
function ans(a){A[k]=a;k++;show()}$('y').onclick=()=>ans('y');$('n').onclick=()=>ans('n');$('u').onclick=()=>ans('u');$('b').onclick=()=>{if(k){k--;show()}};
document.onkeydown=e=>{if(k<C.length&&'ynu'.includes(e.key))ans(e.key)};
function end(){$('q').hidden=true;$('d').hidden=false;$('v').src='';let s='';for(const g of['traced','guessed']){let y=0,n=0,u=0;C.forEach((c,i)=>{if(c.kind==g){if(A[i]=='y')y++;else if(A[i]=='n')n++;else u++}});
s+=g+' shots: '+y+' right, '+n+' wrong, '+u+" can't tell"+(y+n?' ('+Math.round(100*y/(y+n))+'%)':'')+'. '}$('s').textContent=s;$('o').value=s+'\\n'+C.map((c,i)=>c.id+'='+A[i]).join(' ')}show()</script>"""

if __name__ == "__main__":
    a = sys.argv[1:]; n = 40
    if "--n" in a:
        i = a.index("--n"); n = int(a[i + 1]); del a[i:i + 2]
    rng = np.random.default_rng(7); jobs = a[1:]; clips = []
    for j, wv in enumerate(jobs):
        work, video = wv.split("="); work = Path(work); C, fps, box = pick(work)
        for kind, share in (("traced", .6), ("guessed", .4)):
            K = [c for c in C if c["kind"] == kind]; m = min(len(K), round(n * share / len(jobs)))
            for i in rng.choice(len(K), m, replace=False):
                c = K[i]
                with tempfile.NamedTemporaryFile(suffix=".mp4") as t:
                    clip(video, c, fps, box, t.name); v = base64.b64encode(Path(t.name).read_bytes()).decode()
                clips.append({"id": f"{work.name}@{c['t']:.2f}:{c['team']}", "team": c["team"], "kind": kind, "v": v})
    rng.shuffle(clips)
    Path(a[0]).write_text(PAGE.replace("__DATA__", json.dumps(clips)))
    print(len(clips), "clips", f"{Path(a[0]).stat().st_size / 1e6:.1f} MB")
