"""Render sample views of an ingested scene and report timings.
    python samples/render_sample.py --scene ~/data/i4c_cache/snemi3d_AC4 --out out/snemi3d_AC4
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
ap.add_argument("--res", default="1280x720")
a, _ = ap.parse_known_args()
W, H = (int(x) for x in a.res.split("x"))
os.makedirs(a.out, exist_ok=True)

from i4c.sim import Session  # noqa: E402

s = Session(W, H)
res = {"ok": False, "boot_s": s.boot_s}
try:
    import numpy as np

    res["open_s"] = s.open(os.path.expanduser(a.scene))
    m = s.meta
    res.update(scene=m["scene"], n_neurons=m["n_neurons"], n_faces=m["n_faces"])

    t = time.time()
    for _ in range(60):
        s.app.update()
    res["frame_ms"] = round((time.time() - t) / 60 * 1000, 1)

    res["overview_ms"] = s.save(os.path.join(a.out, "overview.png"), accum=8)
    s.frame_scene(direction=(0.0, 0.0, 1.0))
    res["top_ms"] = s.save(os.path.join(a.out, "top.png"), accum=8)
    s.frame_scene(direction=(-1.0, -0.6, 0.5))
    res["fast_1frame_ms"] = s.save(os.path.join(a.out, "overview_fast.png"), accum=1)

    big = [n["id"] for n in m["neurons"][:5]]
    s.set_slices_visible(False)
    s.show_only(big)
    s.frame_scene()
    res["top5_ms"] = s.save(os.path.join(a.out, "top5_neurons.png"), accum=8)
    s.show_only(big[:1])
    s.frame_neuron(big[0])
    res["neuron_ms"] = s.save(os.path.join(a.out, "largest_neuron.png"), accum=8)
    s.show_all()
    s.set_slices_visible(True)

    # agent-style loop: 30 random camera moves, one fresh frame each
    rng = np.random.default_rng(0)
    t = time.time()
    stds = []
    for _ in range(30):
        s.frame_scene(direction=rng.normal(size=3))
        stds.append(float(s.capture().std()))
    res["agent_view_ms"] = round((time.time() - t) / 30 * 1000, 1)
    res["agent_view_min_std"] = round(min(stds), 2)
    res["ok"] = True
except Exception:
    res["error"] = traceback.format_exc()
    print(res["error"], flush=True)
finally:
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[i4c] RESULT", json.dumps(res), flush=True)
    s.close()
