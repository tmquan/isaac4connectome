"""Scene-size benchmark against a running server: load a scene, then time RTX and volume views of it.
    python samples/bench_scene.py microns 105000_80000_16500_16x16x10um [--force] [--report out.json] [--shots dir]
"""
import argparse
import json
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.client import Client  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("name")
ap.add_argument("--force", action="store_true")
ap.add_argument("--max-neurons", type=int, default=0)
ap.add_argument("--report", default="")
ap.add_argument("--shots", default="")
a = ap.parse_args()
c = Client()
VIEWS = ["iso", "iso2", "front", "side"]
t = time.time()
info = c.call("load_scene", dataset=a.dataset, name=a.name, force=a.force, max_neurons=a.max_neurons)
load_ms = (time.time() - t) * 1000
rep = {"scene": info["scene"], "shape_zyx": info["shape_zyx"], "voxel_nm_zyx": info["voxel_nm_zyx"], "size_um_xyz": info["size_um_xyz"],
       "n_neurons": info["n_neurons"], "n_faces": info["n_faces"], "n_contacts": info["n_contacts"],
       "ingest_s": info["ingest_s"], "open_s": info["open_s"], "load_scene_ms": round(load_ms, 1)}
print(f"scene {info['scene']}: shape {info['shape_zyx']} voxel {info['voxel_nm_zyx']} nm, {info['n_neurons']} neurons, {info['n_faces']} faces, "
      f"ingest {info['ingest_s']} s, open {info['open_s']} s", flush=True)
ids = [n["id"] for n in c.call("list_neurons", limit=5)["neurons"]]


def timed(label, n, fn):
    xs = []
    for i in range(n):
        t = time.perf_counter()
        r = fn(i)
        xs.append((time.perf_counter() - t) * 1000)
    rep[label] = {"first_ms": round(xs[0], 1), "median_ms": round(st.median(xs[1:] or xs), 1), "max_ms": round(max(xs[1:] or xs), 1), "n": n}
    print(f"  {label:<34s} first {xs[0]:8.1f} ms   then median {rep[label]['median_ms']:7.1f}  max {rep[label]['max_ms']:7.1f} ms", flush=True)
    return r


def keep(tag, cmd, **kw):
    data, r = c.call_image(cmd, save=False, **kw)
    if a.shots and data:
        os.makedirs(a.shots, exist_ok=True)
        with open(os.path.join(a.shots, f"{info['scene']}_{tag}.{r.get('format', 'png')}"), "wb") as f:
            f.write(data)
    return r


timed("rtx all neurons accum=1", 9, lambda i: c.call("render", view=VIEWS[i % 4], accum=1, slices=False, save=False))
timed("rtx all neurons accum=8", 5, lambda i: c.call("render", view=VIEWS[i % 4], accum=8, slices=False, save=False))
timed("rtx top5 accum=1", 9, lambda i: c.call("render", ids=ids, view=VIEWS[i % 4], accum=1, save=False))
r = timed("volume seg all", 21, lambda i: c.call("render_volume", view=VIEWS[i % 4], save=False))
rep["volume_first_call_load_s"] = None
timed("volume seg top5 + slices", 21, lambda i: c.call("render_volume", ids=ids, slices=True, view=VIEWS[i % 4], save=False))
timed("neuron_info", 20, lambda i: c.call("neuron_info", id=ids[i % len(ids)]))
timed("contacts", 20, lambda i: c.call("contacts", id=ids[i % len(ids)], top=5))
keep("rtx_all", "render", accum=8, slices=False)
keep("rtx_top5_slices", "render", ids=ids, slices=True, accum=8)
keep("vol_all", "render_volume")
keep("vol_top5_slices", "render_volume", ids=ids, slices=True)
if a.report:
    with open(a.report, "w") as f:
        json.dump(rep, f, indent=1)
