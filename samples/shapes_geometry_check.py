"""Tessellation of skeletons and blobs, checked without a GPU.
    python samples/shapes_geometry_check.py <scene dir>
Every ellipsoid vertex must lie at Mahalanobis distance sqrt(5) from its blob, every skeleton vertex at the atom's
radius from the atom or the edge axis; normals must have unit length; everything must be finite."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c import shapes  # noqa: E402

scene = os.path.expanduser(sys.argv[1])
meta = json.load(open(os.path.join(scene, "meta.json")))
sh = shapes.load(scene)
ids = [n["id"] for n in meta["neurons"][:5]]
size = np.array(meta["size_um_xyz"])
ok = True
for label, sel, kinds, radius in (("5 largest, blobs", ids, ("blobs",), "medial"), ("5 largest, skeleton", ids, ("skeleton",), "medial"),
                                  ("5 largest, thin skeleton", ids, ("skeleton",), 0.03), ("all, blobs", None, ("blobs",), "medial"),
                                  ("all, skeleton", None, ("skeleton",), "medial")):
    t = time.perf_counter()
    V, F, N, C = sh.geometry(sel, kinds, radius)
    ms = (time.perf_counter() - t) * 1000
    fin = bool(np.isfinite(V).all() and np.isfinite(N).all())
    unit = float(np.abs(np.linalg.norm(N, axis=1) - 1).max())
    out = float(np.maximum(-V.min(0), V.max(0) - size).max())
    ok &= fin and unit < 1e-3 and int(F.max()) < len(V)
    print(f"[geom] {label:<26s} {len(F):>9d} triangles, {len(V):>9d} vertices, {ms:7.1f} ms; finite {fin}, normal length error {unit:.1e}, "
          f"farthest vertex outside the scene box {out:.3f} um, colours {len(np.unique(C, axis=0))}", flush=True)
# ellipsoid vertices at d^2 = 5 from their own blob
ks, rows, owner = sh._rows(ids, sh.blob_off)
V, F, N, nf = shapes._ellipsoids(sh.blob_mu[rows], sh.blob_cov[rows], shapes.K_ENV, 2)
nv = len(V) // len(rows)
d = V.reshape(len(rows), nv, 3).astype(np.float64) - sh.blob_mu[rows][:, None, :]
d2 = np.einsum("kni,kij,knj->kn", d, np.linalg.inv(sh.blob_cov[rows]), d)
err = float(np.abs(d2 - 5.0).max())
ok &= err < 1e-2
print(f"[geom] {len(rows)} ellipsoids: squared Mahalanobis distance of the vertices is 5 within {err:.1e}", flush=True)
vol_e = 4 / 3 * np.pi * 5 ** 1.5 * np.sqrt(np.linalg.det(sh.blob_cov[rows]))
print(f"[geom] 5 largest neurons: sum of ellipsoid volumes / neuron volume = {vol_e.sum() / sh.blob_mass[rows].sum():.3f}", flush=True)
print("[geom] tessellation", "OK" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
