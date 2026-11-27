"""How well do a neuron's blobs give back its voxels? Per neuron, alone (no competition between neurons): voxels
inside any of its ellipsoids d^2 <= 5 against its voxels. Also the union of its medial balls (atoms) against its voxels.
    python samples/shapes_decode_check.py <scene dir> [shapes file, default <scene dir>/shapes.npz] [n largest, default 12]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c import shapes  # noqa: E402

scene = os.path.expanduser(sys.argv[1])
path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(scene, "shapes.npz")
M = int(sys.argv[3]) if len(sys.argv) > 3 else 12
meta = json.load(open(os.path.join(scene, "meta.json")))
seg = np.load(os.path.join(scene, "seg.npy"))
sh = shapes.Shapes(path)
vz, vy, vx = (float(v) for v in meta["voxel_nm_zyx"])
h = np.array([vx, vy, vz]) / 1000.0                               # um (x, y, z)
Z, Y, X = seg.shape
rows = []
for k in range(min(M, len(sh.ids))):
    nid = int(sh.ids[k])
    mask = seg == nid
    a, b = sh.atom_off[k], sh.atom_off[k + 1]
    c, d = sh.blob_off[k], sh.blob_off[k + 1]
    out = {"id": nid, "blobs": int(d - c)}
    for name, mus, covs in (("blobs", sh.blob_mu[c:d], sh.blob_cov[c:d]),
                            ("balls", sh.atom_xyz[a:b].astype(np.float64), (sh.atom_r[a:b].astype(np.float64) ** 2 / 5.0)[:, None, None] * np.eye(3)[None])):
        sup = np.zeros(seg.shape, bool)
        for mu, cov in zip(mus, covs):
            half = np.sqrt(5.0 * np.diag(cov))
            lo = np.maximum(np.floor((mu - half) / h).astype(int), 0)
            hi = np.minimum(np.ceil((mu + half) / h).astype(int) + 1, [X, Y, Z])
            if np.any(hi <= lo):
                continue
            gx, gy, gz = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            dx, dy, dz = (gx + 0.5) * h[0] - mu[0], (gy + 0.5) * h[1] - mu[1], (gz + 0.5) * h[2] - mu[2]
            Si = np.linalg.inv(cov)
            d2 = (Si[0, 0] * dx * dx + Si[1, 1] * dy * dy + Si[2, 2] * dz * dz + 2 * (Si[0, 1] * dx * dy + Si[0, 2] * dx * dz + Si[1, 2] * dy * dz))
            sup[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] |= np.transpose(d2 <= 5.0, (2, 1, 0))
        tp = int((sup & mask).sum())
        out.update({f"{name}_coverage": tp / int(mask.sum()), f"{name}_purity": tp / max(1, int(sup.sum())), f"{name}_iou": tp / int((sup | mask).sum())})
    rows.append(out)
med = lambda key: (float(np.median([r[key] for r in rows])), float(min(r[key] for r in rows)), float(max(r[key] for r in rows)))
p = sh.params
print(f"[decode] {meta['scene']} skeleton const {p['const_nm']} nm, blob const {p['blob_const_nm']} nm, beta {p['beta']}: {len(rows)} largest neurons, median [min, max]; "
      f"blobs per neuron {int(med('blobs')[0])} [{int(med('blobs')[1])}, {int(med('blobs')[2])}]", flush=True)
for key in ("blobs_coverage", "blobs_purity", "blobs_iou", "balls_coverage", "balls_purity"):
    m = med(key)
    print(f"[decode]   {key:<16s} {m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}]", flush=True)
