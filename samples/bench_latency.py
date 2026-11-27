"""How many frames until the captured image has converged after a camera move / visibility change?
    python samples/bench_latency.py --scene <cache dir> --out <dir> --tag base [--/kit/flag=value ...]
"""
import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="base")
ap.add_argument("--res", default="1280x720")
a, extra = ap.parse_known_args()
os.makedirs(a.out, exist_ok=True)

from i4c.sim import KIT_FLAGS, Session  # noqa: E402

W, H = (int(x) for x in a.res.split("x"))
s = Session(W, H, kit_flags=KIT_FLAGS + [x for x in extra if x.startswith("--/")])
res = {"ok": False, "tag": a.tag, "flags": [x for x in extra if x.startswith("--/")]}
try:
    import numpy as np

    res["open_s"] = s.open(os.path.expanduser(a.scene))

    def small():
        x = np.asarray(s._ann.get_data())[..., :3].astype(np.float32)
        h, w = x.shape[0] // 16 * 16, x.shape[1] // 16 * 16
        return x[:h, :w].reshape(h // 16, 16, w // 16, 16, 3).mean((1, 3))      # block mean kills RTX grain

    def converge(change, n=20):
        for _ in range(12):
            s.app.update()
        before = small()
        change()
        t = time.time()
        fr, ts = [], []
        for _ in range(n):
            s.app.update()
            fr.append(small())
            ts.append((time.time() - t) * 1000)
        final = np.mean(fr[-3:], 0)
        d = [float(np.abs(f - final).mean()) for f in fr]
        total = float(np.abs(before - final).mean())
        tol = max(d[-3:]) * 1.5 + 0.02 * total + 0.15
        first = next(i for i, x in enumerate(d) if x <= tol)
        delay = next(i for i, x in enumerate(d) if x <= 0.25 * total) + 1 if total > 0.5 else 0
        return {"delay_frames": delay, "delay_ms": round(ts[delay - 1], 1) if delay else 0.0, "frames": first + 1, "ms": round(ts[first], 1), "change": round(total, 2), "diff": [round(x, 2) for x in d[:10]]}

    views = [(1.0, -1.0, 0.7), (-1.0, 0.4, 0.3)]
    k = [0]

    def move():
        k[0] += 1
        s.frame_scene(direction=views[k[0] % 2])

    big = [n["id"] for n in s.meta["neurons"][:5]]
    t = time.time()
    for _ in range(40):
        s.app.update()
    res["frame_ms"] = round((time.time() - t) / 40 * 1000, 1)
    res["camera"] = [converge(move) for _ in range(4)]
    res["hide_395"] = converge(lambda: s.show_only(big))
    res["show_all"] = converge(s.show_all)
    res["hide_slices"] = converge(lambda: s.set_slices_visible(False))
    res["ok"] = True
except Exception:
    res["error"] = traceback.format_exc()
    print(res["error"], flush=True)
finally:
    with open(os.path.join(a.out, f"{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[i4c] RESULT", json.dumps(res), flush=True)
    s.close()
