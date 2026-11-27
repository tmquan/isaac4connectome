"""Pilot of the medial and Gaussian-blob representations defined in docs/representations.md. CPU only, no Isaac Sim.
    python smoke/representations_pilot.py <scene dir> <out dir> [n largest neurons, default 12]
    python smoke/representations_pilot.py synthetic <out dir>          # straight tubes with known answers

Per region: voxel region R -> inside distance D (anisotropic EDT, nm, centre to nearest centre outside R) -> TEASAR
curve skeleton (kimimaro) with radius r = D at each node -> medial atoms (anchors spaced along the skeleton by
beta * r) -> medial cells (voxel -> nearest skeleton node -> nearest anchor along the skeleton) -> one moment-matched
Gaussian per cell (mass, mean, covariance + h^2/12) -> decoded back with the hard rule d^2 <= 5.
"""
import json
import os
import sys
import time

import edt
import kimimaro
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

K2 = 5.0                                                     # squared Mahalanobis radius of a blob's support
MARGIN = np.array([2, 16, 16])
# straight tube, chain of moment-matched blobs, hard support d^2 <= 5: covered fraction of the tube (docs, section 4.6)
X0 = 1 / np.sqrt(12)
TUBE_COVERAGE = 2 * (X0 + 1.25 * ((0.5 - X0) - 0.8 * (0.125 - X0 ** 3)))


def skeleton(mask, h, const):
    sk = kimimaro.skeletonize(mask.astype(np.uint32), anisotropy=tuple(h), dust_threshold=0, fix_branching=True, fix_borders=False,
                              fill_holes=False, progress=False, parallel=1,
                              teasar_params={"scale": 1.5, "const": const, "pdrf_scale": 100000, "pdrf_exponent": 4,
                                             "soma_acceptance_threshold": 3500, "soma_detection_threshold": 750,
                                             "soma_invalidation_const": 300, "soma_invalidation_scale": 2})
    s = sk.get(1)
    if s is None or len(s.vertices) == 0:
        return np.zeros((0, 3), int), np.zeros((0, 2), int), np.zeros(0)
    idx = np.rint(np.asarray(s.vertices, np.float64) / h).astype(int)      # node -> voxel index (z, y, x) in the crop
    return idx, np.asarray(s.edges, int), np.asarray(s.radii, np.float64)


def ball_union(mask, h, idx, r2):
    """Union of the open balls B(node, r): voxel centres with squared distance < r2. Returns (recall, precision, false voxels)."""
    cov = np.zeros(mask.shape, bool)
    for (k, j, i), q in zip(idx, r2):
        w = np.ceil(np.sqrt(q) / h).astype(int)
        lo = np.maximum([k - w[0], j - w[1], i - w[2]], 0)
        hi = np.minimum([k + w[0] + 1, j + w[1] + 1, i + w[2] + 1], mask.shape)
        zz, yy, xx = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        d2 = ((zz - k) * h[0]) ** 2 + ((yy - j) * h[1]) ** 2 + ((xx - i) * h[2]) ** 2
        cov[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= d2 < q
    inside = int((cov & mask).sum())
    return inside / int(mask.sum()), inside / max(1, int(cov.sum())), int(cov.sum()) - inside


def analyse(name, mask, h, lo, n=None, out=None, keep_atoms=False):
    """mask: bool (z, y, x); h: voxel size nm (z, y, x); lo: index of mask[0, 0, 0] in the scene; n: neuron row of meta.json."""
    t0 = time.time()
    vz, vy, vx = h
    nvox = int(mask.sum())
    # ---- voxel space: moments
    zz, yy, xx = np.nonzero(mask)
    P = (np.stack([zz, yy, xx], 1) + lo + 0.5) * h              # voxel centres, nm, scene frame, (z, y, x)
    centroid = P.mean(0)
    # ---- inside distance, squared (exact: sums of squares of whole multiples of the voxel size), nm^2
    Dsq = edt.edtsq(mask, anisotropy=(vz, vy, vx), black_border=False, parallel=8).astype(np.float64)
    Dv = np.sqrt(Dsq[mask])
    pole = np.unravel_index(int(np.argmax(Dsq)), Dsq.shape)
    inside = lambda q: bool(np.all(q >= 0) and np.all(q < mask.shape) and mask[tuple(q)])
    row = {"id": name, "voxels": nvox, "volume_um3": round(nvox * vz * vy * vx / 1e9, 4), "crop_shape": list(mask.shape),
           "D_median_nm": round(float(np.median(Dv)), 1), "D_p90_nm": round(float(np.quantile(Dv, 0.9)), 1), "D_max_nm": round(float(Dv.max()), 1),
           "frac_voxels_D_le_one_section": round(float((Dv <= vz).mean()), 4),
           "volume_centroid_inside": inside(np.floor(centroid / h).astype(int) - lo), "max_ball_centre_inside": bool(mask[pole]),
           "bytes_voxel_run": int(nvox * 8)}
    if n is not None:
        vm = np.array(n["centroid_um"])[::-1] * 1000.0          # mesh vertex mean (x, y, z) um -> (z, y, x) nm
        row.update({"mesh_vertex_mean_inside": inside(np.floor(vm / h).astype(int) - lo), "mesh_vertices": n["n_vertices"],
                    "mesh_faces": n["n_faces"], "bytes_mesh": int(n["n_vertices"] * 12 + n["n_faces"] * 12)})
    # ---- medial space: TEASAR skeleton at two pruning scales
    for const in (300, 100):
        idx, edges, r_k = skeleton(mask, h, const)
        if len(idx) == 0:
            row[f"skel{const}_nodes"] = 0
            continue
        r2 = Dsq[tuple(idx.T)]                                  # exact squared radius of the maximal ball at each node
        r = np.sqrt(r2)
        Pn = (idx + lo + 0.5) * h
        elen = np.linalg.norm(Pn[edges[:, 0]] - Pn[edges[:, 1]], axis=1) if len(edges) else np.zeros(0)
        deg = np.bincount(edges.ravel(), minlength=len(idx)) if len(edges) else np.zeros(len(idx), int)
        g = coo_matrix((elen, (edges[:, 0], edges[:, 1])), shape=(len(idx), len(idx))).tocsr()
        rec, prec, false = ball_union(mask, h, idx, r2)
        _, _, false_f32 = ball_union(mask, h, idx, r_k * r_k)     # same test with the library's float32 radii
        row.update({f"skel{const}_nodes": int(len(idx)), f"skel{const}_cable_um": round(float(elen.sum()) / 1000, 2),
                    f"skel{const}_branch_points": int((deg >= 3).sum()), f"skel{const}_end_points": int((deg == 1).sum()),
                    f"skel{const}_r_median_nm": round(float(np.median(r)), 1),
                    f"skel{const}_nodes_outside_region": int((~mask[tuple(idx.T)]).sum()),
                    f"skel{const}_radius_vs_library_max_abs_nm": round(float(np.abs(r - r_k).max()), 4),
                    f"skel{const}_ball_recall": round(rec, 4), f"skel{const}_ball_precision": round(prec, 6),
                    f"skel{const}_ball_false_voxels": false, f"skel{const}_ball_false_voxels_float32_radius": false_f32,
                    f"skel{const}_cylinder_volume_ratio": round(float((np.pi * ((r[edges[:, 0]] + r[edges[:, 1]]) / 2) ** 2 * elen).sum() / (nvox * vz * vy * vx)), 3),
                    f"skel{const}_bytes": int(len(idx) * 16 + len(edges) * 8)})
        if const != 100:
            continue
        # ---- Gaussian space: anchors every beta * r along the skeleton, cells, moment-matched blobs
        node_of_voxel = cKDTree(Pn).query(P, workers=8)[1]
        order = np.argsort(-r)
        for beta in (1.0, 2.0, 4.0):
            covered = np.zeros(len(idx), bool)
            anchors = []
            for a in order:
                if covered[a]:
                    continue
                anchors.append(int(a))
                d = dijkstra(g, directed=False, indices=int(a), limit=beta * max(r[a], h.min()))
                covered |= np.isfinite(d)
            anchors = np.sort(np.array(anchors))
            _, _, src = dijkstra(g, directed=False, indices=anchors, min_only=True, return_predecessors=True)
            src = np.where(src < 0, anchors[cKDTree(Pn[anchors]).query(Pn)[1]], src)   # nodes in components without an anchor
            cell_of_node = np.searchsorted(anchors, src)
            cell = cell_of_node[node_of_voxel]
            K = len(anchors)
            cnt = np.bincount(cell, minlength=K).astype(float)
            keep = cnt > 0
            mu = np.stack([np.bincount(cell, weights=P[:, a], minlength=K) for a in range(3)], 1) / np.maximum(cnt, 1)[:, None]
            Q = P - mu[cell]
            S = np.zeros((K, 3, 3))
            for a in range(3):
                for b in range(a, 3):
                    S[:, a, b] = S[:, b, a] = np.bincount(cell, weights=Q[:, a] * Q[:, b], minlength=K) / np.maximum(cnt, 1)
            S += np.diag(h ** 2 / 12.0)                          # a voxel is a uniform box, not a point
            # the medial atom of each cell: cable length inside the cell, mean radius, tangent (principal axis of its nodes)
            nn = np.bincount(cell_of_node, minlength=K).astype(float)
            ell = (np.bincount(cell_of_node[edges[:, 0]], weights=elen / 2, minlength=K)
                   + np.bincount(cell_of_node[edges[:, 1]], weights=elen / 2, minlength=K)) if len(edges) else np.zeros(K)
            rbar = np.bincount(cell_of_node, weights=r, minlength=K) / np.maximum(nn, 1)
            branched = np.bincount(cell_of_node, weights=(deg != 2).astype(float), minlength=K) > 0
            cn = np.stack([np.bincount(cell_of_node, weights=Pn[:, a], minlength=K) for a in range(3)], 1) / np.maximum(nn, 1)[:, None]
            Qn = Pn - cn[cell_of_node]
            Sn = np.zeros((K, 3, 3))
            for a in range(3):
                for b in range(a, 3):
                    Sn[:, a, b] = Sn[:, b, a] = np.bincount(cell_of_node, weights=Qn[:, a] * Qn[:, b], minlength=K)
            tan = np.linalg.eigh(Sn)[1][:, :, 2]
            s_par2 = np.einsum("ka,kab,kb->k", tan, S, tan)
            s_perp2 = (np.trace(S, axis1=1, axis2=2) - s_par2) / 2
            tube = keep & ~branched & (nn >= 3) & (ell > 0)       # unbranched interior cells: the atom is a plain tube piece
            # atom graph: one node per cell (centroid of its skeleton nodes), an edge where two cells meet along the skeleton
            ce = np.unique(np.sort(cell_of_node[edges], axis=1), axis=0) if len(edges) else np.zeros((0, 2), int)
            ce = ce[ce[:, 0] != ce[:, 1]]
            atom_cable = float(np.linalg.norm(cn[ce[:, 0]] - cn[ce[:, 1]], axis=1).sum())
            mu, S, cnt = mu[keep], S[keep], cnt[keep]
            ev = np.linalg.eigvalsh(S)                           # ascending, nm^2
            cl, cp, cs = (ev[:, 2] - ev[:, 1]) / ev[:, 2], (ev[:, 1] - ev[:, 0]) / ev[:, 2], ev[:, 0] / ev[:, 2]
            cls = np.argmax(np.stack([cl, cp, cs], 1), 1)
            # decode: hard rule d^2 <= 5 over the crop
            sup = np.zeros(mask.shape, bool)
            Sinv = np.linalg.inv(S)
            half = np.sqrt(K2 * np.stack([S[:, 0, 0], S[:, 1, 1], S[:, 2, 2]], 1))
            for m_, Si, hf in zip(mu, Sinv, half):
                a0 = np.maximum(np.floor((m_ - hf) / h).astype(int) - lo, 0)
                a1 = np.minimum(np.ceil((m_ + hf) / h).astype(int) - lo + 1, mask.shape)
                if np.any(a1 <= a0):
                    continue
                gz, gy, gx = np.ogrid[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]]
                dz, dy, dx = (gz + lo[0] + 0.5) * vz - m_[0], (gy + lo[1] + 0.5) * vy - m_[1], (gx + lo[2] + 0.5) * vx - m_[2]
                d2 = (Si[0, 0] * dz * dz + Si[1, 1] * dy * dy + Si[2, 2] * dx * dx
                      + 2 * (Si[0, 1] * dz * dy + Si[0, 2] * dz * dx + Si[1, 2] * dy * dx))
                sup[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]] |= d2 <= K2
            tp = int((sup & mask).sum())
            b = f"blob_b{beta:g}"
            row.update({f"{b}_count": int(len(mu)), f"{b}_coverage": round(tp / nvox, 4), f"{b}_purity": round(tp / max(1, int(sup.sum())), 4),
                        f"{b}_iou": round(tp / int((sup | mask).sum()), 4),
                        f"{b}_support_over_volume": round(float((4 / 3 * np.pi * K2 ** 1.5 * np.sqrt(np.linalg.det(S))).sum() / (nvox * vz * vy * vx)), 3),
                        f"{b}_needle_sheet_blob": [int((cls == c).sum()) for c in range(3)],
                        f"{b}_tube_cells": int(tube.sum()), f"{b}_bytes": int(len(mu) * 44),
                        f"{b}_atom_edges": int(len(ce)), f"{b}_atom_cable_um": round(atom_cable / 1000, 2),
                        f"{b}_atom_cable_over_path": round(atom_cable / max(float(elen.sum()), 1e-9), 3)})
            if tube.any():
                row.update({f"{b}_2sigma_perp_over_r": round(float(np.median(2 * np.sqrt(s_perp2[tube]) / rbar[tube])), 3),
                            f"{b}_sigma_par_over_len_sqrt12": round(float(np.median(np.sqrt(s_par2[tube]) / (ell[tube] / np.sqrt(12)))), 3),
                            f"{b}_cell_len_over_r": round(float(np.median(ell[tube] / rbar[tube])), 3)})
            if beta == 2.0 and keep_atoms and out:
                np.savez_compressed(os.path.join(out, f"neuron_{name}_atoms.npz"), skeleton_zyx_nm=Pn, skeleton_edges=edges, skeleton_r_nm=r,
                                    blob_mu_zyx_nm=mu, blob_cov_zyx_nm2=S, blob_voxels=cnt, crop_lo=lo, voxel_nm_zyx=h)
    row["seconds"] = round(time.time() - t0, 1)
    return row


KEYS = ("D_median_nm", "D_max_nm", "frac_voxels_D_le_one_section", "skel300_nodes", "skel300_cable_um", "skel300_ball_recall", "skel300_ball_precision",
        "skel100_nodes", "skel100_cable_um", "skel100_branch_points", "skel100_r_median_nm", "skel100_nodes_outside_region",
        "skel100_radius_vs_library_max_abs_nm", "skel100_ball_recall", "skel100_ball_precision", "skel100_ball_false_voxels",
        "skel100_ball_false_voxels_float32_radius", "skel100_cylinder_volume_ratio",
        "blob_b1_count", "blob_b1_coverage", "blob_b1_purity", "blob_b1_iou", "blob_b2_count", "blob_b2_coverage", "blob_b2_purity", "blob_b2_iou",
        "blob_b4_count", "blob_b4_coverage", "blob_b4_purity", "blob_b4_iou", "blob_b2_support_over_volume",
        "blob_b1_2sigma_perp_over_r", "blob_b2_2sigma_perp_over_r", "blob_b4_2sigma_perp_over_r",
        "blob_b1_sigma_par_over_len_sqrt12", "blob_b2_sigma_par_over_len_sqrt12", "blob_b4_sigma_par_over_len_sqrt12",
        "blob_b2_cell_len_over_r", "blob_b1_atom_cable_um", "blob_b2_atom_cable_um", "blob_b4_atom_cable_um",
        "blob_b1_atom_cable_over_path", "blob_b2_atom_cable_over_path", "blob_b4_atom_cable_over_path", "bytes_voxel_run", "bytes_mesh", "skel100_bytes", "blob_b2_bytes")


def tube_mask(h, R, L, axis):
    """Solid straight tube of radius R and length L (nm) about the unit vector axis (z, y, x), voxel = inside if its centre is."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    ext = np.abs(axis) * L / 2 + R * np.sqrt(1 - axis ** 2) + 3 * h
    n = (2 * np.ceil(ext / h)).astype(int)
    g = [(np.arange(k) + 0.5) * hh - k * hh / 2 for k, hh in zip(n, h)]
    Zc, Yc, Xc = np.meshgrid(*g, indexing="ij", sparse=True)
    t = Zc * axis[0] + Yc * axis[1] + Xc * axis[2]
    rad2 = Zc ** 2 + Yc ** 2 + Xc ** 2 - t ** 2
    return (np.abs(t) <= L / 2) & (rad2 <= R * R)


def main():
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    if sys.argv[1] == "synthetic":
        print(f"[i4c] synthetic tubes; predictions for a straight tube: 2 sigma_perp / r = 1, sigma_par / (len / sqrt 12) = 1, "
              f"coverage by the hard support = {TUBE_COVERAGE:.4f}, medial-ball false voxels = 0", flush=True)
        cases = [("iso8_R100_x", (8, 8, 8), 100, 3000, (0, 0, 1)), ("iso8_R100_oblique", (8, 8, 8), 100, 3000, (1, 1, 1)),
                 ("iso4_R200_x", (4, 4, 4), 200, 3000, (0, 0, 1)),
                 ("cremi_R100_x", (40, 4, 4), 100, 3000, (0, 0, 1)), ("cremi_R100_z", (40, 4, 4), 100, 4000, (1, 0, 0)),
                 ("cremi_R300_x", (40, 4, 4), 300, 6000, (0, 0, 1)), ("cremi_R300_xz", (40, 4, 4), 300, 6000, (1, 0, 1))]
        rows = []
        for name, hh, R, L, ax in cases:
            h = np.array(hh, float)
            row = analyse(name, tube_mask(h, R, L, ax), h, np.zeros(3, int))
            row.update({"R_nm": R, "L_nm": L})
            rows.append(row)
            print(f"[i4c] tube {name:<18s} R {R} L {L}: r_median {row.get('skel100_r_median_nm')} nm, nodes {row.get('skel100_nodes')}, "
                  f"ball false voxels {row.get('skel100_ball_false_voxels')} (float32 radius: {row.get('skel100_ball_false_voxels_float32_radius')}), "
                  f"ball recall {row.get('skel100_ball_recall')}; beta 2: blobs {row.get('blob_b2_count')}, tube cells {row.get('blob_b2_tube_cells')}, "
                  f"2sigma_perp/r {row.get('blob_b2_2sigma_perp_over_r')}, sigma_par ratio {row.get('blob_b2_sigma_par_over_len_sqrt12')}, "
                  f"coverage {row.get('blob_b2_coverage')}, purity {row.get('blob_b2_purity')}; beta 4: coverage {row.get('blob_b4_coverage')}, "
                  f"2sigma_perp/r {row.get('blob_b4_2sigma_perp_over_r')}, sigma_par ratio {row.get('blob_b4_sigma_par_over_len_sqrt12')}; "
                  f"length / L: voxel path {row.get('skel100_cable_um', 0) * 1000 / L:.3f}, atom graph beta 1/2/4 "
                  f"{row.get('blob_b1_atom_cable_um', 0) * 1000 / L:.3f}/{row.get('blob_b2_atom_cable_um', 0) * 1000 / L:.3f}/{row.get('blob_b4_atom_cable_um', 0) * 1000 / L:.3f}", flush=True)
        json.dump(rows, open(os.path.join(out, "synthetic_rows.json.txt"), "w"), indent=1)
        return
    import fastremap
    scene = os.path.expanduser(sys.argv[1])
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    meta = json.load(open(os.path.join(scene, "meta.json")))
    seg = np.load(os.path.join(scene, "seg.npy"), mmap_mode="r")
    h = np.array([float(v) for v in meta["voxel_nm_zyx"]])       # nm, array order (z, y, x)
    comp, mapping = fastremap.renumber(np.ascontiguousarray(seg), preserve_zero=True, in_place=False)
    objs = ndimage.find_objects(comp)
    print(f"[i4c] scene {meta['scene']} shape {seg.shape} voxel (z, y, x) {h.tolist()} nm, {meta['n_neurons']} neurons; pilot on the {N} largest", flush=True)
    rows = []
    for n in meta["neurons"][:N]:
        nid = n["id"]
        sl = objs[int(mapping[nid]) - 1]
        lo = np.maximum(np.array([s.start for s in sl]) - MARGIN, 0)
        hi = np.minimum(np.array([s.stop for s in sl]) + MARGIN, seg.shape)
        mask = np.asarray(comp[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) == int(mapping[nid])
        row = analyse(nid, mask, h, lo, n=n, out=out, keep_atoms=len(rows) == 0)
        row["bytes_voxel_run"] = int(row["voxels"] * seg.dtype.itemsize)
        rows.append(row)
        print("[i4c] neuron", json.dumps(row), flush=True)
    json.dump(rows, open(os.path.join(out, "pilot_rows.json.txt"), "w"), indent=1)
    num = lambda k: np.array([r_[k] for r_ in rows if k in r_ and not isinstance(r_[k], (list, bool))], float)
    print("[i4c] SUMMARY over", len(rows), "neurons (median [min, max])")
    for k in KEYS:
        v = num(k)
        if len(v):
            print(f"[i4c]   {k:<42s} {np.median(v):12.6g}  [{v.min():.6g}, {v.max():.6g}]")
    for k in ("volume_centroid_inside", "mesh_vertex_mean_inside", "max_ball_centre_inside"):
        print(f"[i4c]   {k:<42s} {sum(bool(r_[k]) for r_ in rows)} of {len(rows)}")
    tot = lambda k: int(sum(r_.get(k, 0) for r_ in rows))
    print(f"[i4c]   totals: voxels {tot('voxels')}, mesh faces {tot('mesh_faces')}, skeleton nodes (const 100) {tot('skel100_nodes')}, "
          f"blobs beta 1/2/4: {tot('blob_b1_count')}/{tot('blob_b2_count')}/{tot('blob_b4_count')}; needle/sheet/blob at beta 2: "
          f"{np.sum([r_['blob_b2_needle_sheet_blob'] for r_ in rows if 'blob_b2_needle_sheet_blob' in r_], 0).tolist()}")


main()
