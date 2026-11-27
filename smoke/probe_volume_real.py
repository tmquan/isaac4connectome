"""Native RTX volume on real data: OpenVDB grids written inside Kit from a cached scene, attached as UsdVol.Volume
in the scene's own coordinates, with and without an OmniVolumeDensity material, next to the neuron meshes.

    python smoke/probe_volume_real.py <scene cache dir> <out dir>

For every variant: a PNG, the mean image change against the empty scene, how much of the mesh silhouette the
volume covers and how much of the volume falls outside it (alignment), and the frame time.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.ingest import color_for  # noqa: E402
from i4c.sim import Session  # noqa: E402

SCENE = os.path.expanduser(sys.argv[1])
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
VDB = os.path.join(OUT, "vdb")
os.makedirs(VDB, exist_ok=True)
DS = int(os.environ.get("I4C_VDB_DS", "4"))                       # in-plane downsampling of the grids
s = Session(1280, 720)
res = {"scene": SCENE, "ds": DS, "variants": {}}
try:
    import carb.settings
    import omni.kit.commands
    import openvdb
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdVol

    st = carb.settings.get_settings()
    res["open_s"] = s.open(SCENE)
    stage, meta = s.stage, s.meta
    em = np.load(os.path.join(SCENE, "em.npy"), mmap_mode="r")
    seg = np.load(os.path.join(SCENE, "seg.npy"), mmap_mode="r")
    vz, vy, vx = meta["voxel_nm_zyx"]
    dx, dy, dz = vx * DS / 1000.0, vy * DS / 1000.0, vz / 1000.0
    ids = [n["id"] for n in meta["neurons"][:5]]
    Z, Y, X = seg.shape
    Yc, Xc = Y // DS * DS, X // DS * DS
    seg_d = np.ascontiguousarray(seg[:, DS // 2:Yc:DS, DS // 2:Xc:DS])
    em_d = np.asarray(em[:, :Yc, :Xc], dtype=np.float32).reshape(Z, Yc // DS, DS, Xc // DS, DS).mean(axis=(2, 4)) / 255.0
    print(f"[i4c] scene {meta['scene']} grid {seg_d.shape} voxel um xyz=({dx:.4f}, {dy:.4f}, {dz:.4f}) openvdb {getattr(openvdb, '__version__', '?')}", flush=True)

    def write_vdb(name, arr_zyx):
        t = time.time()
        g = openvdb.FloatGrid()
        g.copyFromArray(np.ascontiguousarray(arr_zyx.transpose(2, 1, 0).astype(np.float32)))
        # index (i, j, k) -> scene micrometres, voxel centres at (i + 0.5) * d: the grid sits where the meshes are
        g.transform = openvdb.createLinearTransform([[dx, 0, 0, 0], [0, dy, 0, 0], [0, 0, dz, 0], [0.5 * dx, 0.5 * dy, 0.5 * dz, 1]])
        g.name = "density"
        try:
            g.gridClass = openvdb.GridClass.FOG_VOLUME
        except Exception:
            pass
        p = os.path.join(VDB, name + ".vdb")
        openvdb.write(p, grids=[g])
        return p, round(time.time() - t, 2), os.path.getsize(p)

    files = {}
    t_all = time.time()
    for i in ids:
        m = (seg_d == i).astype(np.float32)
        files[("mask1", i)] = write_vdb(f"n{i}_1", m)
        files[("mask40", i)] = write_vdb(f"n{i}_40", m * 40.0)
    mem = np.clip((1.0 - em_d - 0.35) / 0.4, 0.0, 1.0)
    files[("membrane", 0)] = write_vdb("membrane", mem * 6.0)
    res["vdb_write_s"] = round(time.time() - t_all, 2)
    res["vdb_bytes"] = {f"{k[0]}_{k[1]}": v[2] for k, v in files.items()}
    print(f"[i4c] wrote {len(files)} vdb files in {res['vdb_write_s']} s; sizes kB: " + ", ".join(f"{k[0]}_{k[1]}={v[2] // 1024}" for k, v in files.items()), flush=True)

    UsdGeom.Xform.Define(stage, "/World/Vol")

    def group(name):
        UsdGeom.Xform.Define(stage, f"/World/Vol/{name}")
        UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/Vol/{name}")).MakeInvisible()
        return f"/World/Vol/{name}"

    def add_volume(path, vdb):
        v = UsdVol.Volume.Define(stage, path)
        a = UsdVol.OpenVDBAsset.Define(stage, path + "/density")
        a.CreateFilePathAttr(Sdf.AssetPath(vdb))
        a.CreateFieldNameAttr("density")
        v.CreateFieldRelationship("density", a.GetPath())
        return v

    def add_material(path, vdb, rgb, scale):
        omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniVolumeDensity.mdl", mtl_name="OmniVolumeDensity", mtl_path=path)
        sh = UsdShade.Shader(stage.GetPrimAtPath(path + "/Shader"))
        sh.CreateInput("volume_density_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(vdb))
        sh.CreateInput("volume_albedo", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("volume_density_scale", Sdf.ValueTypeNames.Float).Set(float(scale))
        return UsdShade.Material(stage.GetPrimAtPath(path))

    g = group("plain1")
    for i in ids:
        add_volume(f"{g}/n{i}", files[("mask1", i)][0])
    g = group("plain40")
    for i in ids:
        add_volume(f"{g}/n{i}", files[("mask40", i)][0])
    g = group("plain40_displaycolor")
    for i in ids:
        v = add_volume(f"{g}/n{i}", files[("mask40", i)][0])
        UsdGeom.Gprim(v.GetPrim()).CreateDisplayColorAttr([Gf.Vec3f(*color_for(i))])
    g = group("material_on_volume")
    for i in ids:
        v = add_volume(f"{g}/n{i}", files[("mask1", i)][0])
        mat = add_material(f"/World/Looks/vol_a_{i}", files[("mask1", i)][0], color_for(i), 40.0)
        UsdShade.MaterialBindingAPI.Apply(v.GetPrim()).Bind(mat)
    g = group("material_on_box")
    sx, sy, sz = meta["size_um_xyz"]
    for i in ids:
        cube = UsdGeom.Cube.Define(stage, f"{g}/n{i}")
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(sx / 2, sy / 2, sz / 2))
        xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        mat = add_material(f"/World/Looks/vol_b_{i}", files[("mask1", i)][0], color_for(i), 40.0)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    g = group("membrane")
    add_volume(f"{g}/em", files[("membrane", 0)][0])
    for _ in range(30):
        s.app.update()

    bb = np.array([s._by_id[i]["bbox_um"] for i in ids])
    s.set_slices_visible(False)
    s.set_synapses_visible(False)
    s.frame_box(bb[:, 0].min(0), bb[:, 1].max(0))

    def shot(name, accum=8, settle=12):
        img = s.capture(settle=settle, accum=accum)
        Image.fromarray(img).save(os.path.join(OUT, name + ".png"))
        t = time.perf_counter()
        for _ in range(20):
            s.app.update()
        return img.astype(np.float32), round((time.perf_counter() - t) / 20 * 1000, 1)

    s.show_only([])
    empty, f_empty = shot("00_empty")
    s.show_only(ids)
    ref, f_mesh = shot("01_meshes_top5")
    sil = np.abs(ref - empty).max(axis=2) > 12                     # mesh silhouette
    res["mesh_frame_ms"], res["empty_frame_ms"], res["silhouette_px"] = f_mesh, f_empty, int(sil.sum())
    print(f"[i4c] meshes top5: frame {f_mesh} ms (empty {f_empty} ms), silhouette {int(sil.sum())} px", flush=True)

    def variant(name, grp, with_meshes=False, **kw):
        s.show_only(ids if with_meshes else [])
        UsdGeom.Imageable(stage.GetPrimAtPath(grp)).MakeVisible()
        img, fms = shot(name, **kw)
        UsdGeom.Imageable(stage.GetPrimAtPath(grp)).MakeInvisible()
        ch = np.abs(img - empty).max(axis=2) > 12
        r = {"diff": round(float(np.abs(img - empty).mean()), 3), "frame_ms": fms, "changed_px": int(ch.sum()),
             "covers_silhouette": round(float((ch & sil).sum() / max(1, sil.sum())), 3),
             "outside_silhouette": round(float((ch & ~sil).sum() / max(1, ch.sum())), 3),
             "mean_rgb_changed": [round(float(x), 1) for x in (img[ch].mean(axis=0) if ch.any() else np.zeros(3))]}
        res["variants"][name] = r
        print(f"[i4c] {name}: {json.dumps(r)}", flush=True)

    variant("02_plain_density1", "/World/Vol/plain1")
    variant("03_plain_density40", "/World/Vol/plain40")
    variant("04_plain_density40_displaycolor", "/World/Vol/plain40_displaycolor")
    variant("05_material_on_volume", "/World/Vol/material_on_volume")
    variant("06_material_on_box", "/World/Vol/material_on_box")
    variant("07_plain40_with_meshes", "/World/Vol/plain40", with_meshes=True)
    s.frame_scene()
    s.show_only([])
    empty, _ = shot("08_empty_scene_view")
    sil = np.ones(empty.shape[:2], bool)
    variant("09_membrane_fog", "/World/Vol/membrane")
    s.frame_box(bb[:, 0].min(0), bb[:, 1].max(0))
    for mode in ("PathTracing",):
        st.set("/rtx/rendermode", mode)
        for _ in range(30):
            s.app.update()
        s.show_only([])
        empty, _ = shot("10_empty_pathtraced", accum=1, settle=64)
        s.show_only(ids)
        ref, _ = shot("11_meshes_pathtraced", accum=1, settle=64)
        sil = np.abs(ref - empty).max(axis=2) > 12
        variant("12_plain_density40_pathtraced", "/World/Vol/plain40", accum=1, settle=64)
        variant("13_material_on_volume_pathtraced", "/World/Vol/material_on_volume", accum=1, settle=64)
        variant("14_material_on_box_pathtraced", "/World/Vol/material_on_box", accum=1, settle=64)
    keys = {}

    def walk(prefix, node, depth=0):
        if isinstance(node, dict) and depth < 6:
            for k, v in node.items():
                walk(prefix + "/" + k, v, depth + 1)
        elif any(w in prefix.lower() for w in ("vdb", "volum", "index")):
            keys[prefix] = node if not isinstance(node, (dict, list)) else "..."

    for root in ("/rtx", "/rtx-transient", "/renderer"):
        walk(root, st.get(root) or {})
    res["settings"] = keys
    print("[i4c] settings mentioning vdb/volume/index:", json.dumps(keys)[:3000], flush=True)
    res["ok"] = True
except Exception:
    res["error"] = traceback.format_exc()
    print(res["error"], flush=True)
finally:
    with open(os.path.join(OUT, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[i4c] RESULT", json.dumps({k: v for k, v in res.items() if k not in ("settings", "variants")})[:1500], flush=True)
    s.close()
