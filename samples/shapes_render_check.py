"""Skeleton and blob views through the render server: summaries, images and per-frame times.
    python samples/shapes_render_check.py <out dir> [url]
Needs a running server with a scene loaded; builds the shapes through the server if the scene has none."""
import io
import json
import math
import os
import statistics
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.client import Client  # noqa: E402

out = sys.argv[1]
c = Client(sys.argv[2] if len(sys.argv) > 2 else None)
os.makedirs(out, exist_ok=True)
info = c.call("scene_info")
print(f"[shapes] scene {info['scene']}: shapes {json.dumps(info['shapes'])}", flush=True)
if not info["shapes"]["available"]:
    t = time.time()
    r = c.call("build_shapes")
    print(f"[shapes] build_shapes through the server: {time.time() - t:.1f} s -> {json.dumps(r)}", flush=True)
ns = c.call("list_neurons", limit=20)["neurons"]
ids = [n["id"] for n in ns[:5]]
print("[shapes] skeleton", json.dumps(c.call("skeleton", id=ids[0])), flush=True)
b = c.call("blobs", id=ids[0], top=2)
print("[shapes] blobs", json.dumps(b), flush=True)
print(f"[shapes] neuron {ids[0]}: volume from blobs {b['volume_um3']} um3, from the voxel count {ns[0]['volume_um3']} um3", flush=True)


def direction(az, el=26.3):
    a, e = math.radians(az), math.radians(el)
    return [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]


def shot(name, **kw):
    t = time.perf_counter()
    data, res = c.call_image("render_volume", save=False, fmt="png" if name else "jpg", **kw)
    ms = (time.perf_counter() - t) * 1000
    if name:
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
    return ms, res, data


def sil(data):
    a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
    return np.abs(a - np.median(a[:30, :30].reshape(-1, 3), 0)).max(2) > 18


views = {"voxel": dict(mode="seg"), "skeleton": dict(rep="skeleton"), "skeleton_thin": dict(rep="skeleton", skeleton_radius="thin"),
         "blobs": dict(rep="blobs"), "skeleton_blobs": dict(rep="skeleton+blobs")}
S = {}
for name, kw in views.items():
    ms, res, data = shot(f"top5_{name}.png", ids=ids, slices=False, direction=direction(-45), **kw)       # first call builds the mesh
    S[name] = sil(data)
    times = [shot(None, ids=ids, slices=False, direction=direction(-45 - 3 * k), **kw)[0] for k in range(60)]
    print(f"[shapes] {name:<15s} first call {ms:7.1f} ms (triangles {res.get('triangles', '-')}, mesh build {res.get('mesh_build_ms', '-')} ms); "
          f"orbit of 60 frames: median {statistics.median(times):.1f} ms, max {max(times):.1f} ms", flush=True)
    shot(f"top5_{name}_slices.png", ids=ids, slices=True, synapses=True, direction=direction(-45), **kw)
iou = lambda a, b: (a & b).sum() / max(1, (a | b).sum())
for name in ("skeleton", "blobs"):
    A, B = S["voxel"], S[name]
    print(f"[shapes] silhouette of {name} against the voxel view, 5 neurons, same camera: overlap (IoU) {iou(A, B):.3f}, "
          f"covers {(A & B).sum() / A.sum():.3f} of the voxel silhouette, {(B & ~A).sum() / B.sum():.3f} of its own pixels fall outside it", flush=True)
for name, kw in (("blobs", dict(rep="blobs")), ("skeleton", dict(rep="skeleton"))):
    ms, res, _ = shot(f"all_{name}.png", ids=None, slices=False, direction=direction(30, 40), **kw)
    t2 = [shot(None, ids=None, slices=False, direction=direction(30 + 3 * k, 40), **kw)[0] for k in range(20)]
    print(f"[shapes] all neurons as {name}: first call {ms:.0f} ms (triangles {res['triangles']}, mesh build {res['mesh_build_ms']} ms), "
          f"then median {statistics.median(t2):.1f} ms per frame", flush=True)
ms, res, _ = shot("pair_blobs.png", ids=ids[:2], slices=False, zoom=1.5, direction=direction(-45), rep="blobs")
ms, res, _ = shot("pair_voxel.png", ids=ids[:2], slices=False, zoom=1.5, direction=direction(-45), mode="seg")
ms, res, _ = shot("pair_skeleton.png", ids=ids[:2], slices=False, zoom=1.5, direction=direction(-45), rep="skeleton")
print("[shapes] render check done", flush=True)
