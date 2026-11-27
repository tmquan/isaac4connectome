"""Checks of the cached skeletons and blobs of a scene against its voxels (CPU, no server).
    python samples/shapes_check.py <scene dir> [n neurons to check, default 60]
Exact by construction, so tested with a tight tolerance: per neuron, the blobs' total volume, mass-weighted centroid
and merged covariance equal the voxel body's (covariance includes the cell term h^2/12); every skeleton node and the
interior point lie inside the neuron. Exit code 1 if any of these fails."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c import shapes  # noqa: E402

scene = os.path.expanduser(sys.argv[1])
M = int(sys.argv[2]) if len(sys.argv) > 2 else 60
meta = json.load(open(os.path.join(scene, "meta.json")))
seg = np.load(os.path.join(scene, "seg.npy"))
sh = shapes.load(scene)
if sh is None:
    print("[shapes] no shapes.npz in", scene)
    sys.exit(1)
vz, vy, vx = (float(v) for v in meta["voxel_nm_zyx"])
h = np.array([vx, vy, vz]) / 1000.0                              # um, (x, y, z)
print(f"[shapes] {meta['scene']}: {json.dumps(sh.summary())}", flush=True)
rng = np.random.default_rng(0)
N = len(sh.ids)
pick = sorted(set(range(min(M // 2, N))) | set(rng.choice(N, size=min(M - M // 2, N), replace=False).tolist()))
worst = {"volume_rel": 0.0, "centroid_um": 0.0, "cov_rel": 0.0}
outside_nodes = outside_poles = total_nodes = 0
atoms_inside = atoms_total = 0
lookup = lambda xyz: seg[tuple(np.clip(np.floor(xyz / h).astype(int)[:, ::-1], 0, np.array(seg.shape) - 1).T)]
for k in pick:
    nid = int(sh.ids[k])
    a, b = sh.blob_off[k], sh.blob_off[k + 1]
    w, mu, cov = sh.blob_mass[a:b], sh.blob_mu[a:b], sh.blob_cov[a:b]
    a, b = sh.atom_off[k], sh.atom_off[k + 1]
    zz, yy, xx = np.nonzero(seg == nid)
    P = (np.stack([xx, yy, zz], 1) + 0.5) * h
    vol, c = len(P) * float(np.prod(h)), P.mean(0)
    C = np.cov(P.T, bias=True) + np.diag(h ** 2 / 12.0)
    cb = (w[:, None] * mu).sum(0) / w.sum()
    d = mu - cb
    Cb = (w[:, None, None] * (cov + d[:, :, None] * d[:, None, :])).sum(0) / w.sum()
    worst["volume_rel"] = max(worst["volume_rel"], abs(w.sum() - vol) / vol)
    worst["centroid_um"] = max(worst["centroid_um"], float(np.abs(cb - c).max()))
    worst["cov_rel"] = max(worst["cov_rel"], float(np.abs(Cb - C).max() / np.abs(C).max()))
    sa, sb = sh.skel_off[k], sh.skel_off[k + 1]
    outside_nodes += int((lookup(sh.skel_xyz[sa:sb].astype(np.float64)) != nid).sum())
    total_nodes += int(sb - sa)
    outside_poles += int(lookup(sh.pole_xyz[k][None, :])[0] != nid)
    atoms_inside += int((lookup(sh.atom_xyz[a:b].astype(np.float64)) == nid).sum())
    atoms_total += int(b - a)
ok = worst["volume_rel"] < 1e-9 and worst["centroid_um"] < 1e-6 and worst["cov_rel"] < 1e-6 and outside_nodes == 0 and outside_poles == 0
print(f"[shapes] {len(pick)} neurons checked: worst volume error {worst['volume_rel']:.2e} (relative), centroid {worst['centroid_um']:.2e} um, "
      f"covariance {worst['cov_rel']:.2e} (relative)", flush=True)
print(f"[shapes] skeleton nodes outside their neuron: {outside_nodes} of {total_nodes}; interior points outside: {outside_poles} of {len(pick)}; "
      f"atom centres inside (not required): {atoms_inside} of {atoms_total}", flush=True)
blobs_per = np.diff(sh.blob_off)
print(f"[shapes] blobs per neuron: median {int(np.median(blobs_per))}, max {int(blobs_per.max())}; "
      f"file {os.path.getsize(os.path.join(scene, 'shapes.npz')) / 1e6:.1f} MB", flush=True)
print("[shapes] invariants", "OK" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
