"""Volume -> scene cache: per-neuron meshes (USD), EM slice planes (textures), meta.json.

    python -m i4c.ingest snemi3d AC4
    python -m i4c.ingest cremi3d A --max-neurons 300

Scene convention: 1 stage unit = 1 micrometre, Z up, axes = voxel (x, y, z).
Cache layout ($I4C_CACHE/<scene>/): scene.usdc, slices/*.png, meta.json
"""
from __future__ import annotations

import argparse
import colorsys
import json
import os
import time

import numpy as np

from . import datasets


def cache_root() -> str:
    return os.environ.get("I4C_CACHE") or os.path.expanduser("~/data/i4c_cache")


def color_for(i: int):
    """Stable, well separated colour per segment id."""
    h = ((int(i) * 0x9E3779B1) & 0xFFFFFFFF) / 2**32
    s = 0.55 + 0.35 * (((int(i) * 0x85EBCA6B) & 0xFFFF) / 65535.0)
    v = 0.75 + 0.25 * (((int(i) * 0xC2B2AE35) & 0xFFFF) / 65535.0)
    return colorsys.hsv_to_rgb(h, s, v)


def ensure_pxr():
    """pxr is importable standalone with usd-core; under pip Isaac Sim it only exists inside a Kit process."""
    try:
        import pxr  # noqa: F401

        return None
    except ImportError:
        import sys

        from isaacsim import SimulationApp

        sys.argv = sys.argv[:1]            # SimulationApp forwards argv to Kit; keep our CLI args out of it
        return SimulationApp({"headless": True})


_MESHER = None
_MESH_SHIFT_NM = (0.0, 0.0, 0.0)
MESH_REGISTRATION = 2          # scene format: 2 = meshes registered to the voxel cells (1 = shifted by one meshing voxel)


def _get_mesh(args):
    i, reduction, max_error_nm = args
    try:
        m = _MESHER.get(int(i), normals=False, reduction_factor=reduction, max_error=max_error_nm, voxel_centered=True)
    except (TypeError, AttributeError):                                 # older zmesh API
        m = _MESHER.get_mesh(int(i), normals=False, simplification_factor=reduction, max_simplification_error=max_error_nm)
    v = (np.asarray(m.vertices, dtype=np.float64) - np.asarray(_MESH_SHIFT_NM)).astype(np.float32) / 1000.0   # nm -> um
    f = np.asarray(m.faces, dtype=np.int32).reshape(-1, 3)
    return int(i), v, f


def mesh_segments(seg_zyx, voxel_nm_zyx, ids, reduction=4, max_error_nm=None, down_xy=1, procs=0):
    """[(id, vertices_um[N,3] xyz, faces[M,3])] with zmesh: one marching-cubes pass, then per-segment
    simplification fanned out over forked workers (the simplifier is single threaded and dominates)."""
    global _MESHER, _MESH_SHIFT_NM
    import multiprocessing as mp

    import zmesh

    vz, vy, vx = voxel_nm_zyx
    fx, fy = vx, vy                                                     # native in-plane voxel
    if down_xy > 1:                                                     # EM is anisotropic: thin xy, thick z
        seg_zyx = seg_zyx[:, ::down_xy, ::down_xy]
        vy, vx = vy * down_xy, vx * down_xy
    lab = np.ascontiguousarray(seg_zyx.transpose(2, 1, 0))              # (x, y, z)
    _MESHER = zmesh.Mesher((vx, vy, vz))
    _MESHER.mesh(lab, close=True)
    # Registration to the voxel cells (cell (i, j, k) = [i, i+1) x [j, j+1) x [k, k+1) times the voxel size):
    #  * close=True pads the volume by one voxel and zmesh does not take it back: a voxel at index 3 comes out
    #    as a surface spanning [4, 5] (measured, smoke/representations_pilot.py). Subtract one meshing voxel.
    #  * [::d] keeps the sample at native index d*j, whose centre is (d*j + 1/2) native voxels, but the mesher
    #    treats it as a cell centred at (d*j + d/2): subtract the difference (d - 1)/2 native voxels in x and y.
    _MESH_SHIFT_NM = (vx + (down_xy - 1) * fx / 2.0, vy + (down_xy - 1) * fy / 2.0, vz)
    max_error_nm = max_error_nm if max_error_nm is not None else 2.0 * min(vx, vy, vz)
    jobs = [(int(i), reduction, max_error_nm) for i in ids]
    procs = procs or min(len(jobs), max(1, (os.cpu_count() or 2) // 2), 48)
    if procs > 1 and len(jobs) > 8:
        with mp.get_context("fork").Pool(procs) as pool:
            out = pool.map(_get_mesh, jobs, chunksize=max(1, len(jobs) // (procs * 4)))
    else:
        out = [_get_mesh(j) for j in jobs]
    _MESHER = None
    return [(i, v, f) for i, v, f in out if len(v) and len(f)]


def contact_table(seg_zyx, voxel_nm_zyx, keep_ids):
    """Touching segment pairs and their shared membrane area (um^2), from voxel faces between different labels."""
    import fastremap

    comp, mapping = fastremap.renumber(seg_zyx, preserve_zero=True, in_place=False)
    inv = np.zeros(len(mapping) + 2, dtype=np.uint64)
    for old, new in mapping.items():
        inv[int(new)] = int(old)
    K = np.uint64(len(mapping) + 2)
    vz, vy, vx = voxel_nm_zyx
    face_um2 = (vy * vx / 1e6, vz * vx / 1e6, vz * vy / 1e6)           # face perpendicular to z, y, x
    acc = {}
    for ax in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[ax], sl_b[ax] = slice(0, -1), slice(1, None)
        a, b = comp[tuple(sl_a)], comp[tuple(sl_b)]
        m = (a != b) & (a != 0) & (b != 0)
        if not m.any():
            continue
        lo = np.minimum(a[m], b[m]).astype(np.uint64)
        hi = np.maximum(a[m], b[m]).astype(np.uint64)
        u, c = np.unique(lo * K + hi, return_counts=True)
        for key, n in zip(u.tolist(), c.tolist()):
            acc[key] = acc.get(key, 0.0) + n * face_um2[ax]
    keep = set(int(i) for i in keep_ids)
    rows = []
    for key, area in acc.items():
        a_id, b_id = int(inv[key // int(K)]), int(inv[key % int(K)])
        if a_id in keep and b_id in keep:
            rows.append((a_id, b_id, round(area, 5)))
    rows.sort(key=lambda r: -r[2])
    return rows


def synapse_table(vol):
    """CREMI3D-style annotations -> [{pre, post, pre_um, post_um}] with segment ids looked up in the labels."""
    ann = vol.extras.get("annotations")
    if not ann or vol.seg is None:
        return []
    vz, vy, vx = vol.voxel_nm_zyx
    Z, Y, X = vol.seg.shape
    loc = {int(i): l for i, l in zip(ann["ids"], np.asarray(ann["locations_nm_zyx"], dtype=np.float64))}

    def seg_at(l):
        z, y, x = (min(max(int(l[k] // v), 0), n - 1) for k, v, n in ((0, vz, Z), (1, vy, Y), (2, vx, X)))
        return int(vol.seg[z, y, x])

    out = []
    for pre, post in np.asarray(ann["partners_pre_post"]).tolist():
        if pre in loc and post in loc:
            a, b = loc[pre], loc[post]
            out.append({"pre": seg_at(a), "post": seg_at(b),
                        "pre_um": [round(a[2] / 1000, 4), round(a[1] / 1000, 4), round(a[0] / 1000, 4)],
                        "post_um": [round(b[2] / 1000, 4), round(b[1] / 1000, 4), round(b[0] / 1000, 4)]})
    return out


SLICE_EPS = 0.002                                                   # um between the two faces of a slice plane
SLICE_COUNTS = [4, 4]
SLICE_INDICES = [0, 1, 2, 3, 7, 6, 5, 4]
SLICE_ST = [(0, 0), (1, 0), (1, 1), (0, 1)] * 2


def slice_points(axis, c, size_um_xyz):
    """Eight corners of an EM slice plane at coordinate c: one quad facing each way, SLICE_EPS apart.
    RTX lights only the front of an emissive face, so a single quad is black when seen from behind."""
    sx, sy, sz = size_um_xyz
    e = SLICE_EPS
    if axis == "z":                                                 # front faces +z
        q = lambda d: [(0, 0, c + d), (sx, 0, c + d), (sx, sy, c + d), (0, sy, c + d)]
        return q(e) + q(-e)
    if axis == "y":                                                 # front faces -y
        q = lambda d: [(0, c + d, 0), (sx, c + d, 0), (sx, c + d, sz), (0, c + d, sz)]
        return q(-e) + q(e)
    q = lambda d: [(c + d, 0, 0), (c + d, sy, 0), (c + d, sy, sz), (c + d, 0, sz)]   # front faces +x
    return q(e) + q(-e)


def _slice_png(arr2d, path):
    from PIL import Image

    a = np.flipud(arr2d)                                                 # texture v=0 is the bottom row
    Image.fromarray(np.repeat(a[..., None], 3, axis=2)).save(path)


def write_scene(vol: datasets.Volume, out_dir: str, min_voxels=500, max_neurons=0, reduction=4, down_xy=0, log=print):
    import fastremap

    os.makedirs(os.path.join(out_dir, "slices"), exist_ok=True)
    t0 = time.time()
    timing = {}
    Z, Y, X = (vol.seg if vol.seg is not None else vol.em).shape
    vz, vy, vx = vol.voxel_nm_zyx
    sx, sy, sz = X * vx / 1000.0, Y * vy / 1000.0, Z * vz / 1000.0     # scene size, um
    if not down_xy:                                                     # auto: only when strongly anisotropic
        down_xy = 2 if vz / max(vx, vy) >= 4 else 1

    # ---- segment table
    ids, meshes = [], []
    counts = {}
    if vol.seg is not None:
        u, c = fastremap.unique(vol.seg, return_counts=True)
        order = np.argsort(-c)
        for k in order:
            if u[k] != 0 and c[k] >= min_voxels:
                ids.append(int(u[k]))
                counts[int(u[k])] = int(c[k])
        if max_neurons:
            ids = ids[:max_neurons]
        timing["unique_s"] = round(time.time() - t0, 2)
        t = time.time()
        meshes = mesh_segments(vol.seg, vol.voxel_nm_zyx, ids, reduction=reduction, down_xy=down_xy)
        timing["mesh_s"] = round(time.time() - t, 2)
        log(f"[i4c] meshed {len(meshes)} segments in {timing['mesh_s']} s")

    # ---- analytics tables + raw arrays for the render server (slice browsing, point lookup)
    contacts, synapses = [], []
    if vol.seg is not None:
        t = time.time()
        contacts = contact_table(vol.seg, vol.voxel_nm_zyx, ids)
        synapses = synapse_table(vol)
        timing["analytics_s"] = round(time.time() - t, 2)
        np.save(os.path.join(out_dir, "seg.npy"), fastremap.refit(vol.seg))
        with open(os.path.join(out_dir, "contacts.json"), "w") as f:
            json.dump(contacts, f)
        with open(os.path.join(out_dir, "synapses.json"), "w") as f:
            json.dump(synapses, f)
    if vol.em is not None:
        np.save(os.path.join(out_dir, "em.npy"), vol.em)

    # ---- EM slice textures (mid planes)
    slices = {}
    if vol.em is not None:
        z0, y0, x0 = Z // 2, Y // 2, X // 2
        _slice_png(vol.em[z0], os.path.join(out_dir, "slices", "z.png"))
        _slice_png(vol.em[:, y0, :], os.path.join(out_dir, "slices", "y.png"))
        _slice_png(vol.em[:, :, x0], os.path.join(out_dir, "slices", "x.png"))
        slices = {"z": z0, "y": y0, "x": x0}

    # ---- USD
    t = time.time()
    app = ensure_pxr()
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

    usd_path = os.path.join(out_dir, "scene.usdc")
    stage = Usd.Stage.CreateNew(usd_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetMetadata("comment", "isaac4connectome scene; 1 unit = 1 micrometre; axes = voxel x, y, z")
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Neurons")

    neurons = []
    for i, v, f in meshes:
        m = UsdGeom.Mesh.Define(stage, f"/World/Neurons/n_{i}")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, dtype=np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.reshape(-1)))
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.CreateDoubleSidedAttr(True)
        lo, hi = v.min(0), v.max(0)
        m.CreateExtentAttr([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())])
        m.CreateDisplayColorAttr([Gf.Vec3f(*color_for(i))])
        p = m.GetPrim()
        p.CreateAttribute("i4c:id", Sdf.ValueTypeNames.String).Set(str(i))
        p.CreateAttribute("i4c:voxels", Sdf.ValueTypeNames.Int64).Set(counts[i])
        neurons.append({
            "id": i, "prim": f"/World/Neurons/n_{i}", "voxels": counts[i],
            "volume_um3": round(counts[i] * vx * vy * vz / 1e9, 5),
            "bbox_um": [[round(float(x), 4) for x in lo], [round(float(x), 4) for x in hi]],
            "centroid_um": [round(float(x), 4) for x in v.mean(0)],
            "n_vertices": int(len(v)), "n_faces": int(len(f)),
        })

    if slices:
        UsdGeom.Scope.Define(stage, "/World/Slices")
        UsdGeom.Scope.Define(stage, "/World/Looks")
        zc, yc, xc = (slices["z"] + 0.5) * vz / 1000.0, (slices["y"] + 0.5) * vy / 1000.0, (slices["x"] + 0.5) * vx / 1000.0
        quads = {ax: slice_points(ax, c, (sx, sy, sz)) for ax, c in (("z", zc), ("y", yc), ("x", xc))}
        for ax, pts in quads.items():
            q = UsdGeom.Mesh.Define(stage, f"/World/Slices/{ax}")
            q.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
            q.CreateFaceVertexCountsAttr(SLICE_COUNTS)
            q.CreateFaceVertexIndicesAttr(SLICE_INDICES)
            q.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            q.CreateDoubleSidedAttr(True)
            q.CreateExtentAttr([Gf.Vec3f(*np.min(pts, 0).tolist()), Gf.Vec3f(*np.max(pts, 0).tolist())])
            st = UsdGeom.PrimvarsAPI(q).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set([Gf.Vec2f(*uv) for uv in SLICE_ST])
            mat = UsdShade.Material.Define(stage, f"/World/Looks/slice_{ax}")
            sh = UsdShade.Shader.Define(stage, f"/World/Looks/slice_{ax}/surface")
            sh.CreateIdAttr("UsdPreviewSurface")
            rd = UsdShade.Shader.Define(stage, f"/World/Looks/slice_{ax}/st")
            rd.CreateIdAttr("UsdPrimvarReader_float2")
            rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tx = UsdShade.Shader.Define(stage, f"/World/Looks/slice_{ax}/tex")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./slices/{ax}.png"))
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
            tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            # emissive only: EM grey values stay as stored instead of being lit (and blown out) by the scene lights
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(mat)

    if synapses:                                                        # red = presynaptic site, cyan = postsynaptic
        pts = [x["pre_um"] for x in synapses] + [x["post_um"] for x in synapses]
        sp = UsdGeom.Points.Define(stage, "/World/Synapses")
        sp.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
        sp.CreateWidthsAttr([0.12] * len(pts))
        col = sp.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        col.Set([Gf.Vec3f(1.0, 0.1, 0.1)] * len(synapses) + [Gf.Vec3f(0.1, 0.9, 1.0)] * len(synapses))

    UsdGeom.Scope.Define(stage, "/World/Lights")
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(1500.0)
    sun.CreateAngleAttr(2.0)
    UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(-40.0, 25.0, 0.0))
    stage.GetRootLayer().Save()
    timing["usd_s"] = round(time.time() - t, 2)

    meta = {
        "scene": vol.name, "usd": usd_path, "unit": "micrometre",
        "shape_zyx": [int(Z), int(Y), int(X)], "voxel_nm_zyx": list(vol.voxel_nm_zyx),
        "size_um_xyz": [round(sx, 4), round(sy, 4), round(sz, 4)],
        "slices_index": slices, "n_neurons": len(neurons), "mesh_registration": MESH_REGISTRATION,
        "mesh_down_xy": int(down_xy), "mesh_reduction": int(reduction),
        "n_contacts": len(contacts), "n_synapses": len(synapses), "em_range": [0, 255],
        "n_vertices": int(sum(n["n_vertices"] for n in neurons)), "n_faces": int(sum(n["n_faces"] for n in neurons)),
        "timing": dict(timing, total_s=round(time.time() - t0, 2)),
        "neurons": neurons,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    log(f"[i4c] scene {vol.name}: {len(neurons)} neurons, {meta['n_faces']} faces, "
        f"{os.path.getsize(usd_path) / 1e6:.1f} MB usd, timing {meta['timing']}")
    if app is not None:
        app.close()
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(datasets.LOADERS))
    ap.add_argument("name")
    ap.add_argument("--min-voxels", type=int, default=500)
    ap.add_argument("--max-neurons", type=int, default=0, help="keep only the N largest (0 = all)")
    ap.add_argument("--reduction", type=int, default=4, help="mesh simplification factor")
    ap.add_argument("--down-xy", type=int, default=0, help="in-plane label downsampling before meshing (0 = auto)")
    ap.add_argument("--out", default="")
    a, _ = ap.parse_known_args()
    t = time.time()
    vol = datasets.load(a.dataset, a.name)
    print(f"[i4c] loaded {vol.name}: em={None if vol.em is None else vol.em.shape} "
          f"seg={None if vol.seg is None else (vol.seg.shape, str(vol.seg.dtype))} in {time.time() - t:.1f} s", flush=True)
    out = a.out or os.path.join(cache_root(), vol.name)
    write_scene(vol, out, a.min_voxels, a.max_neurons, a.reduction, a.down_xy)
    print(f"[i4c] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
