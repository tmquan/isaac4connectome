"""Standalone test of the Warp volume renderer (no Isaac Sim process needed).
    python samples/volren_test.py --scene ~/data/i4c_cache/cremi3d_A --out out/volren
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402

from i4c.volren import VolumeRenderer  # noqa: E402

scene = os.path.expanduser(a.scene)
meta = json.load(open(os.path.join(scene, "meta.json")))
tag = meta["scene"]
t = time.time()
vr = VolumeRenderer(scene, meta)
print(f"[i4c] {tag}: warp {wp.__version__} device={vr.device} volume load {vr.load_s} s (labels={vr.n_labels})", flush=True)

FOCAL, HAP = 50.0, 20.955


def frame(lo, hi, direction, w, h, margin=1.0):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo)) / 2
    hf = 2 * math.atan(HAP / (2 * FOCAL))
    vf = 2 * math.atan(math.tan(hf / 2) * h / w)
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    return (c + d * margin * radius / math.sin(min(hf, vf) / 2)).tolist(), c.tolist()


def shot(name, w=1280, h=720, direction=(1.0, -1.0, 0.7), box=None, n=10, **kw):
    lo, hi = box if box else ((0, 0, 0), meta["size_um_xyz"])
    eye, tgt = frame(lo, hi, direction, w, h)
    t0 = time.time()
    img = vr.render(eye, tgt, w, h, **kw)                       # first call compiles the kernel
    first = (time.time() - t0) * 1000
    t0 = time.time()
    for _ in range(n):
        img = vr.render(eye, tgt, w, h, **kw)
    ms = (time.time() - t0) / n * 1000
    Image.fromarray(img).save(os.path.join(a.out, f"{tag}_{name}.png"))
    print(f"  {name:<22s} {w}x{h}  first={first:8.1f} ms  steady={ms:7.1f} ms  mean={img.mean():.1f} std={img.std():.1f}", flush=True)


big = [n["id"] for n in meta["neurons"][:5]]
bb = np.array([n["bbox_um"] for n in meta["neurons"][:5]])
shot("em_iso", mode="em")
shot("em_top", mode="em", direction=(0.0, 0.0, 1.0))
shot("seg_all", mode="seg")
shot("seg_top5", mode="seg", ids=big, box=(bb[:, 0].min(0), bb[:, 1].max(0)))
shot("seg_top5_soft", mode="seg", ids=big, sigma=6.0, box=(bb[:, 0].min(0), bb[:, 1].max(0)))
shot("em_640", w=640, h=360, mode="em")
shot("em_200steps", mode="em", steps=200)
shot("em_4k", w=3840, h=2160, mode="em", n=3)
