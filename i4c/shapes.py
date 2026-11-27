"""Medial skeletons and Gaussian blobs of every neuron of a scene (docs/representations.md, sections 4 and 5).

    python -m i4c.shapes <scene dir> [--const-nm 300] [--blob-const-nm 100] [--beta 2] [--procs N] [--max-neurons 0]

Per neuron: inside distance D (anisotropic EDT, centre to nearest centre outside) -> TEASAR curve skeleton (kimimaro)
with radius D at each node -> medial atoms (anchor nodes spaced beta * r along the skeleton) and their graph.
Blobs: medial cells (every voxel belongs to the anchor of its nearest skeleton node) -> one moment-matched Gaussian
per cell (mass, mean, covariance + h^2/12). The cells partition the neuron, so its volume, centroid and covariance
are the merged moments of its blobs. The blobs are cut along a second, finer skeleton (pruning 100 nm): measured on
the 12 largest neurons, their voxel overlap is then 0.794 / 0.801 (CREMI3D A / SNEMI3D AC4) against 0.761 / 0.787
along the 300 nm skeleton, whose extra branches matter for a skeleton but not for cells.

Writes <scene dir>/shapes.npz in scene coordinates (micrometres, x y z). CPU only; one forked worker per neuron.
Known limits (docs, 4.6): lengths depend on (const, beta) and are not validated on anisotropic grids; a pruning
constant below about 300 nm grows spurious branches on a 40 nm section grid.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

FORMAT = 2                        # 2: blobs have their own offsets (cut along their own, finer skeleton)
K_ENV = math.sqrt(5.0)            # a uniform solid ellipsoid with semi-axes sqrt(5) * sigma has covariance Sigma
MARGIN = np.array([2, 16, 16])    # voxels (z, y, x) kept around a neuron's bounding box
_G = {}


def _skeleton(mask, h, const_nm):
    import kimimaro

    try:
        sk = kimimaro.skeletonize(mask.astype(np.uint32), anisotropy=tuple(float(v) for v in h), dust_threshold=0,
                                  fix_branching=True, fix_borders=False, fill_holes=False, progress=False, parallel=1,
                                  teasar_params={"scale": 1.5, "const": float(const_nm), "pdrf_scale": 100000, "pdrf_exponent": 4,
                                                 "soma_acceptance_threshold": 3500, "soma_detection_threshold": 750,
                                                 "soma_invalidation_const": 300, "soma_invalidation_scale": 2})
        s = sk.get(1)
    except Exception:
        s = None
    if s is None or len(s.vertices) == 0:
        return np.zeros((0, 3), int), np.zeros((0, 2), int)
    idx = np.rint(np.asarray(s.vertices, np.float64) / h).astype(int)       # node -> voxel index (z, y, x) in the crop
    idx = np.clip(idx, 0, np.array(mask.shape) - 1)
    return idx, np.asarray(s.edges, int).reshape(-1, 2)


def _cells(Pn, r, edges, elen, beta, hmin):
    """Anchor nodes (largest radius first, every node within beta * r(anchor) of one along the skeleton) and the
    anchor of every node. -> (number of anchors, anchor index of each node)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    n = len(Pn)
    g = coo_matrix((elen, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    covered = np.zeros(n, bool)
    anchors = []
    for a in np.argsort(-r):
        if covered[a]:
            continue
        anchors.append(int(a))
        covered |= np.isfinite(dijkstra(g, directed=False, indices=int(a), limit=beta * max(r[a], hmin)))
    anchors = np.sort(np.array(anchors))
    _, _, src = dijkstra(g, directed=False, indices=anchors, min_only=True, return_predecessors=True)
    src = np.where(src < 0, anchors[cKDTree(Pn[anchors]).query(Pn)[1]], src)
    return len(anchors), np.searchsorted(anchors, src)


def _one(k):
    """Skeleton, atoms and blobs of one neuron. Everything returned is in scene coordinates: um, (x, y, z)."""
    import edt
    from scipy.spatial import cKDTree

    nid, label, sl = _G["jobs"][k]
    comp, h, beta = _G["comp"], _G["h"], _G["beta"]
    lo = np.maximum(np.array([s.start for s in sl]) - MARGIN, 0)
    hi = np.minimum(np.array([s.stop for s in sl]) + MARGIN, comp.shape)
    mask = np.asarray(comp[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) == label
    zz, yy, xx = np.nonzero(mask)
    P = (np.stack([zz, yy, xx], 1) + lo + 0.5) * h                           # voxel centres, nm, (z, y, x)
    Dsq = edt.edtsq(mask, anisotropy=tuple(float(v) for v in h), black_border=False, parallel=1)   # float32, exact integers
    pole = np.array(np.unravel_index(int(np.argmax(Dsq)), Dsq.shape))        # centre of the largest inscribed ball

    def skeleton(const):
        idx, edges = _skeleton(mask, h, const)
        fallback = len(idx) == 0
        if fallback:                                                         # no skeleton: one node at the pole
            idx, edges = pole[None, :], np.zeros((0, 2), int)
        r = np.sqrt(Dsq[tuple(idx.T)].astype(np.float64))
        Pn = (idx + lo + 0.5) * h
        elen = np.linalg.norm(Pn[edges[:, 0]] - Pn[edges[:, 1]], axis=1) if len(edges) else np.zeros(0)
        K, con = _cells(Pn, r, edges, elen, beta, float(h.min()))
        nn = np.bincount(con, minlength=K).astype(float)
        cn = np.stack([np.bincount(con, weights=Pn[:, a], minlength=K) for a in range(3)], 1) / nn[:, None]
        return {"edges": edges, "fallback": fallback, "r": r, "Pn": Pn, "elen": elen, "K": K, "con": con, "nn": nn, "cn": cn}

    A = skeleton(_G["const_nm"])                                             # the skeleton that is shown and measured
    B = A if _G["blob_const_nm"] == _G["const_nm"] else skeleton(_G["blob_const_nm"])   # the one the blobs are cut along
    # medial atoms of A
    K, con, edges, elen, Pn, cn = A["K"], A["con"], A["edges"], A["elen"], A["Pn"], A["cn"]
    ell = (np.bincount(con[edges[:, 0]], weights=elen / 2, minlength=K)
           + np.bincount(con[edges[:, 1]], weights=elen / 2, minlength=K)) if len(edges) else np.zeros(K)
    rbar = np.bincount(con, weights=A["r"], minlength=K) / A["nn"]
    Qn = Pn - cn[con]
    Sn = np.zeros((K, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            Sn[:, a, b] = Sn[:, b, a] = np.bincount(con, weights=Qn[:, a] * Qn[:, b], minlength=K)
    tan = np.linalg.eigh(Sn)[1][:, :, 2]
    ce = np.unique(np.sort(con[edges], axis=1), axis=0) if len(edges) else np.zeros((0, 2), int)
    ce = ce[ce[:, 0] != ce[:, 1]]
    # blobs: moments of the medial cells of B (voxel -> nearest node of B -> its anchor)
    KB = B["K"]
    cell = B["con"][cKDTree(B["Pn"]).query(P)[1]]
    cnt = np.bincount(cell, minlength=KB).astype(float)
    cd = np.maximum(cnt, 1.0)                                                # a cell can be empty if two nodes share a voxel
    mu = np.stack([np.bincount(cell, weights=P[:, a], minlength=KB) for a in range(3)], 1) / cd[:, None]
    mu[cnt == 0] = B["cn"][cnt == 0]
    Q = P - mu[cell]
    S = np.zeros((KB, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            S[:, a, b] = S[:, b, a] = np.bincount(cell, weights=Q[:, a] * Q[:, b], minlength=KB) / cd
    S += np.diag(h ** 2 / 12.0)                                              # a voxel is a uniform box, not a point
    x = [2, 1, 0]                                                            # (z, y, x) -> (x, y, z)
    return {"id": nid, "fallback": A["fallback"],
            "skel_xyz": (Pn[:, x] / 1e3).astype(np.float32), "skel_r": (A["r"] / 1e3).astype(np.float32), "skel_edges": edges.astype(np.int32),
            "atom_xyz": (cn[:, x] / 1e3).astype(np.float32), "atom_r": (rbar / 1e3).astype(np.float32),
            "atom_t": tan[:, x].astype(np.float32), "atom_len": (ell / 1e3).astype(np.float32), "atom_edges": ce.astype(np.int32),
            "blob_mu": mu[:, x] / 1e3, "blob_cov": S[:, x][:, :, x] / 1e6, "blob_mass": cnt * float(np.prod(h)) / 1e9,
            "pole_xyz": ((pole + lo + 0.5) * h)[x] / 1e3, "pole_r": math.sqrt(float(Dsq[tuple(pole)])) / 1e3}


def compute(scene_dir, const_nm=300.0, beta=2.0, procs=0, max_neurons=0, log=print, out_path=None, blob_const_nm=100.0):
    """Skeletons, atoms and blobs of the scene's neurons -> <scene_dir>/shapes.npz (or out_path). Returns the summary dict."""
    import fastremap
    from scipy import ndimage

    t0 = time.time()
    with open(os.path.join(scene_dir, "meta.json")) as f:
        meta = json.load(f)
    seg = np.load(os.path.join(scene_dir, "seg.npy"), mmap_mode="r")
    comp, mapping = fastremap.renumber(np.ascontiguousarray(seg), preserve_zero=True, in_place=False)
    objs = ndimage.find_objects(comp)
    neurons = meta["neurons"][:max_neurons] if max_neurons else meta["neurons"]
    jobs = [(int(n["id"]), int(mapping[n["id"]]), objs[int(mapping[n["id"]]) - 1]) for n in neurons]
    _G.update(comp=comp, h=np.array([float(v) for v in meta["voxel_nm_zyx"]]), const_nm=float(const_nm), blob_const_nm=float(blob_const_nm), beta=float(beta), jobs=jobs)
    # a neuron that spans the volume costs a worker several GB (distance field + skeletonisation): keep the pool small
    procs = procs or min(len(jobs), max(1, (os.cpu_count() or 2) // 4), 12)
    if procs > 1 and len(jobs) > 4:
        with mp.get_context("fork").Pool(procs) as pool:
            out = pool.map(_one, range(len(jobs)), chunksize=1)              # largest neurons first, one per task
    else:
        out = [_one(k) for k in range(len(jobs))]
    _G.clear()
    off = lambda key: np.concatenate([[0], np.cumsum([len(o[key]) for o in out])]).astype(np.int64)
    cat = lambda key: np.concatenate([o[key] for o in out])
    so, ao = off("skel_xyz"), off("atom_xyz")
    params = {"format": FORMAT, "const_nm": float(const_nm), "blob_const_nm": float(blob_const_nm), "beta": float(beta), "scale": 1.5, "k_env": K_ENV,
              "scene": meta["scene"], "seconds": 0.0, "procs": int(procs),
              "fallback_neurons": [int(o["id"]) for o in out if o["fallback"]]}
    arrays = dict(
        ids=np.array([o["id"] for o in out], np.int64),
        skel_off=so, skel_xyz=cat("skel_xyz"), skel_r=cat("skel_r"), skel_edge_off=off("skel_edges"),
        skel_edges=np.concatenate([o["skel_edges"] + so[i] for i, o in enumerate(out)]).astype(np.int32),
        atom_off=ao, atom_xyz=cat("atom_xyz"), atom_r=cat("atom_r"), atom_t=cat("atom_t"), atom_len=cat("atom_len"),
        atom_edge_off=off("atom_edges"),
        atom_edges=np.concatenate([o["atom_edges"] + ao[i] for i, o in enumerate(out)]).astype(np.int32),
        blob_off=off("blob_mass"), blob_mu=cat("blob_mu"), blob_cov=cat("blob_cov"), blob_mass=cat("blob_mass"),
        pole_xyz=np.array([o["pole_xyz"] for o in out]), pole_r=np.array([o["pole_r"] for o in out]))
    params["seconds"] = round(time.time() - t0, 1)
    out_path = out_path or os.path.join(scene_dir, "shapes.npz")
    tmp = out_path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, params=np.array(json.dumps(params)), **arrays)
    os.replace(tmp, out_path)
    s = Shapes(out_path).summary()
    log(f"[i4c] shapes {meta['scene']}: {json.dumps(s)}")
    return s


def _icosphere(subdiv):
    t = (1.0 + math.sqrt(5.0)) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdiv):
        mid, g = {}, []
        for a, b, c in f:
            m = []
            for i, j in ((a, b), (b, c), (c, a)):
                key = (min(i, j), max(i, j))
                if key not in mid:
                    p = v[i] + v[j]
                    v.append(p / np.linalg.norm(p))
                    mid[key] = len(v) - 1
                m.append(mid[key])
            g += [(a, m[0], m[2]), (b, m[1], m[0]), (c, m[2], m[1]), (m[0], m[1], m[2])]
        f = g
    return np.array(v, np.float32), np.array(f, np.int32)


def _ellipsoids(mu, cov, scale, subdiv):
    """Triangulated ellipsoids {x : (x - mu)^T cov^-1 (x - mu) <= scale^2} with smooth normals."""
    V0, F0 = _icosphere(subdiv)
    lam, R = np.linalg.eigh(np.asarray(cov, np.float64))
    s = scale * np.sqrt(np.maximum(lam, 1e-12))                              # semi-axes, (K, 3)
    V = np.asarray(mu)[:, None, :] + np.einsum("kij,knj->kni", R, V0[None] * s[:, None, :])
    N = np.einsum("kij,knj->kni", R, V0[None] / s[:, None, :])
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    F = F0[None] + (np.arange(len(mu)) * len(V0))[:, None, None]
    return V.reshape(-1, 3).astype(np.float32), F.reshape(-1, 3).astype(np.int32), N.reshape(-1, 3).astype(np.float32), len(F0)


def _cones(pa, pb, ra, rb, sides=8):
    """Truncated cones between points pa and pb with radii ra and rb (no caps: spheres sit on the joints)."""
    ax = pb - pa
    L = np.linalg.norm(ax, axis=1)
    ok = L > 1e-9
    pa, pb, ra, rb, ax = pa[ok], pb[ok], ra[ok], rb[ok], ax[ok] / L[ok, None]
    ref = np.where(np.abs(ax[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(ax, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(ax, e1)
    th = np.arange(sides) * (2 * math.pi / sides)
    d = np.cos(th)[None, :, None] * e1[:, None, :] + np.sin(th)[None, :, None] * e2[:, None, :]     # (E, sides, 3)
    V = np.concatenate([pa[:, None, :] + ra[:, None, None] * d, pb[:, None, :] + rb[:, None, None] * d], 1)
    N = np.concatenate([d, d], 1)
    j = np.arange(sides)
    j1 = (j + 1) % sides
    F0 = np.concatenate([np.stack([j, j1, j + sides], 1), np.stack([j1, j1 + sides, j + sides], 1)])
    F = F0[None] + (np.arange(len(pa)) * 2 * sides)[:, None, None]
    return V.reshape(-1, 3).astype(np.float32), F.reshape(-1, 3).astype(np.int32), N.reshape(-1, 3).astype(np.float32), ok


class Shapes:
    def __init__(self, path):
        z = np.load(path)
        self.params = json.loads(str(z["params"]))
        for k in z.files:
            if k != "params":
                setattr(self, k, z[k])
        if not hasattr(self, "blob_off"):                          # format 1: one blob per atom
            self.blob_off = self.atom_off
        self.params.setdefault("blob_const_nm", self.params["const_nm"])
        self.index = {int(i): k for k, i in enumerate(self.ids)}

    def summary(self):
        p = self.params
        return {"available": True, "const_nm": p["const_nm"], "blob_const_nm": p["blob_const_nm"], "beta": p["beta"], "neurons": int(len(self.ids)),
                "skeleton_nodes": int(len(self.skel_xyz)), "atoms": int(len(self.atom_xyz)), "blobs": int(len(self.blob_mass)),
                "neurons_without_skeleton": len(p.get("fallback_neurons", [])), "seconds": p.get("seconds")}

    def _rows(self, ids, off):
        ks = [self.index[int(i)] for i in ids if int(i) in self.index] if ids else list(range(len(self.ids)))
        rows = np.concatenate([np.arange(off[k], off[k + 1]) for k in ks]) if ks else np.zeros(0, np.int64)
        owner = np.concatenate([np.full(off[k + 1] - off[k], k) for k in ks]) if ks else np.zeros(0, np.int64)
        return ks, rows, owner

    def skeleton_summary(self, id):
        k = self.index[int(id)]
        a, b = self.skel_off[k], self.skel_off[k + 1]
        e = self.skel_edges[self.skel_edge_off[k]:self.skel_edge_off[k + 1]]
        deg = np.bincount(e.ravel() - a, minlength=b - a)
        ae = self.atom_edges[self.atom_edge_off[k]:self.atom_edge_off[k + 1]]
        r = self.skel_r[a:b]
        return {"id": int(id), "nodes": int(b - a), "branch_points": int((deg >= 3).sum()), "end_points": int((deg == 1).sum()),
                "atoms": int(self.atom_off[k + 1] - self.atom_off[k]), "atom_graph_edges": int(len(ae)),
                "length_um_atom_graph": round(float(np.linalg.norm(self.atom_xyz[ae[:, 0]] - self.atom_xyz[ae[:, 1]], axis=1).sum()), 3),
                "length_um_voxel_path": round(float(np.linalg.norm(self.skel_xyz[e[:, 0]] - self.skel_xyz[e[:, 1]], axis=1).sum()), 3),
                "radius_um_median": round(float(np.median(r)), 4), "radius_um_max": round(float(r.max()), 4),
                "interior_point_um": [round(float(v), 4) for v in self.pole_xyz[k]], "interior_radius_um": round(float(self.pole_r[k]), 4),
                "const_nm": self.params["const_nm"], "beta": self.params["beta"],
                "note": "lengths and branch counts depend on (const_nm, beta) and are relative; the voxel-path length overestimates"}

    def blob_summary(self, id, top=5):
        k = self.index[int(id)]
        a, b = self.blob_off[k], self.blob_off[k + 1]
        w, mu, cov = self.blob_mass[a:b], self.blob_mu[a:b], self.blob_cov[a:b]
        lam = np.linalg.eigvalsh(cov)                                        # ascending, um^2
        cls = np.argmax(np.stack([(lam[:, 2] - lam[:, 1]), (lam[:, 1] - lam[:, 0]), lam[:, 0]], 1), 1)
        c = (w[:, None] * mu).sum(0) / w.sum()
        order = np.argsort(-w)[:int(top)]
        return {"id": int(id), "blobs": int(b - a), "volume_um3": round(float(w.sum()), 5), "centroid_um": [round(float(v), 4) for v in c],
                "needles": int((cls == 0).sum()), "sheets": int((cls == 1).sum()), "balls": int((cls == 2).sum()),
                "sigma_um_median_min_mid_max": [round(float(v), 4) for v in np.median(np.sqrt(lam), 0)],
                "largest": [{"volume_um3": round(float(w[i]), 5), "centre_um": [round(float(v), 4) for v in mu[i]],
                             "semi_axes_um": [round(float(v), 4) for v in K_ENV * np.sqrt(lam[i][::-1])]} for i in order],
                "blob_const_nm": self.params["blob_const_nm"], "beta": self.params["beta"]}

    def geometry(self, ids, kinds, skeleton_radius="medial", blob_scale=None, color_for=None):
        """Triangles of the selected neurons' skeletons and / or blobs -> (V, F, N, C): vertices (um), triangles,
        vertex normals, one colour per triangle. skeleton_radius: 'medial' or a radius in um."""
        from .ingest import color_for as cf

        color_for = color_for or cf
        Vs, Fs, Ns, Cs, nv = [], [], [], [], 0

        def add(V, F, N, owner_of_face):
            nonlocal nv
            Vs.append(V), Fs.append(F + nv), Ns.append(N), Cs.append(owner_of_face)
            nv += len(V)

        if "blobs" in kinds:
            ks, rows, owner = self._rows(ids, self.blob_off)
            if len(rows):
                V, F, N, nf = _ellipsoids(self.blob_mu[rows], self.blob_cov[rows], blob_scale or K_ENV, 2 if len(rows) <= 20000 else 1)
                add(V, F, N, np.repeat(owner, nf))
        if "skeleton" in kinds:
            ks, rows, owner = self._rows(ids, self.atom_off)
            if len(rows):
                r = self.atom_r[rows] if skeleton_radius == "medial" else np.full(len(rows), float(skeleton_radius), np.float32)
                V, F, N, nf = _ellipsoids(self.atom_xyz[rows], (r.astype(np.float64) ** 2)[:, None, None] * np.eye(3)[None], 1.0, 1)
                add(V, F, N, np.repeat(owner, nf))
                e = np.concatenate([self.atom_edges[self.atom_edge_off[k]:self.atom_edge_off[k + 1]] for k in ks]) if ks else np.zeros((0, 2), np.int32)
                if len(e):
                    ra = self.atom_r[e[:, 0]] if skeleton_radius == "medial" else np.full(len(e), float(skeleton_radius))
                    rb = self.atom_r[e[:, 1]] if skeleton_radius == "medial" else ra
                    V, F, N, ok = _cones(self.atom_xyz[e[:, 0]].astype(np.float64), self.atom_xyz[e[:, 1]].astype(np.float64),
                                         np.asarray(ra, np.float64), np.asarray(rb, np.float64))
                    own = np.searchsorted(self.atom_off, e[ok][:, 0], side="right") - 1
                    add(V, F, N, np.repeat(own, 16))
        if not Vs:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
        owner = np.concatenate(Cs)
        table = np.array([color_for(int(i)) for i in self.ids], np.float32)
        return np.concatenate(Vs), np.concatenate(Fs).astype(np.int32), np.concatenate(Ns), table[owner]


def load(scene_dir):
    p = os.path.join(scene_dir, "shapes.npz")
    return Shapes(p) if os.path.isfile(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir")
    ap.add_argument("--const-nm", type=float, default=300.0, help="TEASAR pruning constant of the skeleton (nm)")
    ap.add_argument("--blob-const-nm", type=float, default=100.0, help="pruning constant of the skeleton the blobs are cut along (nm)")
    ap.add_argument("--beta", type=float, default=2.0, help="atom spacing along the skeleton, in units of the local radius")
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--max-neurons", type=int, default=0)
    ap.add_argument("--out", default=None, help="write here instead of <scene dir>/shapes.npz (for experiments)")
    a = ap.parse_args()
    compute(os.path.expanduser(a.scene_dir), a.const_nm, a.beta, a.procs, a.max_neurons, out_path=a.out, blob_const_nm=a.blob_const_nm)


if __name__ == "__main__":
    main()
