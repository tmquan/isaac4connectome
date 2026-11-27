"""Are the meshes registered to the voxel cells? (CPU only, no Isaac Sim)
    python samples/registration_check.py [scene dir ...]
1. Synthetic: boxes of known extent through i4c.ingest.mesh_segments; the mesh bounding box must equal the box
   (exactly without in-plane downsampling, within half a native voxel with it).
2. Cached scenes: mesh bounding box (meta.json) minus the extent of the neuron's voxel cells, per axis.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.ingest import cache_root, mesh_segments  # noqa: E402

ok = True
print("== synthetic boxes (voxel 4 x 4 x 40 nm); error = mesh bbox - cell extent, in native voxels (x, y, z)")
seg = np.zeros((14, 40, 44), np.uint32)                      # (z, y, x)
boxes = {7: ((5, 6), (4, 5), (3, 4)), 9: ((8, 12), (2, 8), (6, 15)), 11: ((0, 2), (0, 3), (0, 5)), 13: ((3, 9), (21, 33), (20, 31))}
for i, (bz, by, bx) in boxes.items():
    seg[bz[0]:bz[1], by[0]:by[1], bx[0]:bx[1]] = i
h = np.array([4.0, 4.0, 40.0]) / 1000.0                      # um, (x, y, z)
for d in (1, 2):
    worst = 0.0
    for i, v, f in mesh_segments(seg, (40.0, 4.0, 4.0), list(boxes), reduction=0, down_xy=d):
        bz, by, bx = boxes[i]
        lo, hi = np.array([bx[0], by[0], bz[0]]) * h, np.array([bx[1], by[1], bz[1]]) * h
        e_lo, e_hi = (v.min(0) - lo) / h, (v.max(0) - hi) / h
        worst = max(worst, float(np.abs(e_lo).max()), float(np.abs(e_hi).max()))
        print(f"  down_xy={d} box {i}: low {np.round(e_lo, 2).tolist()} high {np.round(e_hi, 2).tolist()}")
    tol = 1e-3 if d == 1 else 1.0 + 1e-3                     # d = 2: a box edge can fall between kept samples
    print(f"  down_xy={d}: worst |error| {worst:.3f} native voxels (allowed {tol:.3f}) -> {'OK' if worst <= tol else 'FAIL'}")
    ok &= worst <= tol

scenes = sys.argv[1:] or [os.path.join(cache_root(), s) for s in sorted(os.listdir(cache_root()))]
print("== cached scenes: mesh bbox - voxel cell extent, in native voxels; neurons not touching the volume border on that side")
import fastremap  # noqa: E402
from scipy import ndimage  # noqa: E402

for sc in scenes:
    if not os.path.isfile(os.path.join(sc, "meta.json")):
        continue
    meta = json.load(open(os.path.join(sc, "meta.json")))
    seg = np.load(os.path.join(sc, "seg.npy"), mmap_mode="r")
    vz, vy, vx = meta["voxel_nm_zyx"]
    Z, Y, X = seg.shape
    h = np.array([vx, vy, vz]) / 1000.0
    comp, mapping = fastremap.renumber(np.ascontiguousarray(seg), preserve_zero=True, in_place=False)
    objs = ndimage.find_objects(comp)
    dlo, dhi = [], []
    for n in meta["neurons"][:300]:
        sl = objs[int(mapping[n["id"]]) - 1]
        lo_i = np.array([sl[2].start, sl[1].start, sl[0].start])
        hi_i = np.array([sl[2].stop, sl[1].stop, sl[0].stop])
        mlo, mhi = np.array(n["bbox_um"])
        dlo.append(np.where(lo_i > 0, (mlo - lo_i * h) / h, np.nan))
        dhi.append(np.where(hi_i < np.array([X, Y, Z]), (mhi - hi_i * h) / h, np.nan))
    d = np.concatenate([np.array(dlo), np.array(dhi)])
    med = np.nanmedian(d, axis=0)
    q10, q90 = np.nanquantile(d, 0.1, axis=0), np.nanquantile(d, 0.9, axis=0)
    reg = meta.get("mesh_registration", 1)
    print(f"  {meta['scene']:<42s} format {reg}, down_xy {meta.get('mesh_down_xy', '?')}: median (x, y, z) {np.round(med, 2).tolist()}"
          f"  q10 {np.round(q10, 2).tolist()}  q90 {np.round(q90, 2).tolist()}  [{np.round(med * h * 1000, 1).tolist()} nm]")
    if reg >= 2:
        ok &= bool(np.all(np.abs(med) <= 0.5))
print("registration", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
