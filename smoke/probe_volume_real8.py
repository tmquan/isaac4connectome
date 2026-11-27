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
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdVol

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

    from scipy import ndimage

    files = {}
    t_all = time.time()
    ids20 = [n["id"] for n in meta["neurons"][:20]]
    for i in ids20:
        m = (seg_d == i).astype(np.float32)
        files[("mask40", i)] = write_vdb(f"n{i}_40", m * 40.0)
        if i in ids:
            files[("mask200", i)] = write_vdb(f"n{i}_200", m * 200.0)
            files[("smooth40", i)] = write_vdb(f"n{i}_s40", ndimage.gaussian_filter(m, (0.0, 1.0, 1.0)) * 40.0)
    files[("merged40", 0)] = write_vdb("top5_40", np.isin(seg_d, ids).astype(np.float32) * 40.0)
    res["vdb_write_s"] = round(time.time() - t_all, 2)
    print(f"[i4c] wrote {len(files)} vdb files in {res['vdb_write_s']} s, {sum(v[2] for v in files.values()) // 1024} kB in total", flush=True)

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

    import omni.kit.app

    em_ = omni.kit.app.get_app().get_extension_manager()
    if os.environ.get("I4C_INDEX_COMPOSITE", "1") == "1":         # colormaps had no effect without these (probe 5)
        for ext in ("omni.index.usd", "omni.rtx.index_composite"):
            try:
                ok = em_.set_extension_enabled_immediate(ext, True)
            except Exception as e:
                ok = f"{type(e).__name__}: {e}"
            print(f"[i4c] enable {ext}: {ok}", flush=True)
        for _ in range(20):
            s.app.update()

    def colormap_material(path, rgb, domain=(0.0, 1.0), opacity=1.0):
        """IndeX volume material as omni.index.settings.core writes it: an empty volume shader whose 'colormap'
        input is fed by a Colormap prim (transfer function over the grid values)."""
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, path + "/VolumeShader")
        mat.CreateVolumeOutput("nvindex").ConnectToSource(sh.CreateOutput("volume", Sdf.ValueTypeNames.Token))
        cm = stage.DefinePrim(path + "/Colormap", "Colormap")
        cm_out = cm.CreateAttribute("outputs:colormap", Sdf.ValueTypeNames.Token)
        sh.CreateInput("colormap", Sdf.ValueTypeNames.Token).ConnectToSource(cm_out.GetPath())
        cm.CreateAttribute("colormapSource", Sdf.ValueTypeNames.Token).Set("rgbaPoints")
        cm.CreateAttribute("xPoints", Sdf.ValueTypeNames.FloatArray).Set([0.0, 0.5, 1.0])
        cm.CreateAttribute("rgbaPoints", Sdf.ValueTypeNames.Float4Array).Set(
            [Gf.Vec4f(rgb[0], rgb[1], rgb[2], 0.0), Gf.Vec4f(rgb[0], rgb[1], rgb[2], opacity), Gf.Vec4f(rgb[0], rgb[1], rgb[2], opacity)])
        cm.CreateAttribute("domain", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*domain))
        return mat

    XAC = None
    try:
        from omni.index.settings.core.presets import VolumeShaderPresets

        XAC = VolumeShaderPresets.get("Red Shader")
        print("[i4c] XAC preset loaded:", len(XAC), "chars; has header:", "NV_IDX_XAC_VERSION_1_0" in XAC, flush=True)
    except Exception as e:
        print(f"[i4c] XAC preset unavailable: {type(e).__name__}: {e}", flush=True)

    def xac_for(rgb, level):
        """The preset 'Red Shader' with the colour fixed to rgb and opacity 1 where the grid value exceeds level."""
        old = "        sample_color.x = 1.f;\r\n" if "sample_color.x = 1.f;\r\n" in XAC else "        sample_color.x = 1.f;\n"
        assert old in XAC
        return XAC.replace(old, f"        sample_color.x = {rgb[0]:.4f}f;\n        sample_color.y = {rgb[1]:.4f}f;\n        sample_color.z = {rgb[2]:.4f}f;\n"
                                f"        sample_color.w = (sample_value > {level:.3f}f) ? 1.f : 0.f;\n")

    def cm_group(name, kind, which, domain=(0.0, 40.0), opacity=1.0, composite=False, xac=False, skip=False):
        g = group(name)
        for i in which:
            v = add_volume(f"{g}/n{i}", files[(kind, i)][0])
            mat = colormap_material(f"/World/Looks/{name}_{i}", color_for(i), domain, opacity)
            UsdShade.MaterialBindingAPI.Apply(v.GetPrim()).Bind(mat)
            if xac and XAC:
                UsdShade.Shader(stage.GetPrimAtPath(f"/World/Looks/{name}_{i}/VolumeShader")).SetSourceCode(xac_for(color_for(i), 20.0), "xac")
            if composite:                                         # drawn by IndeX and composited into the RTX frame ...
                v.GetPrim().CreateAttribute("nvindex:composite", Sdf.ValueTypeNames.Bool, custom=True).Set(True)
            if skip:                                              # ... and not a second time (in grey) by RTX itself
                v.GetPrim().CreateAttribute("omni:rtx:skip", Sdf.ValueTypeNames.Bool, custom=True).Set(True)
        return g

    cm_group("cm_skip", "mask40", ids, composite=True, skip=True)
    cm_group("xac_skip", "mask40", ids, composite=True, skip=True, xac=True)
    cm_group("cm_skip_half", "mask40", ids, composite=True, skip=True, opacity=0.25)
    cm_group("cm_skip_smooth", "smooth40", ids, composite=True, skip=True)
    cm_group("cm_skip_top20", "mask40", ids20, composite=True, skip=True)
    g = group("plain_5")
    for i in ids:
        add_volume(f"{g}/n{i}", files[("mask40", i)][0])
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
    s.show_only(ids20)
    _, f_mesh20 = shot("01b_meshes_top20")
    print(f"[i4c] meshes top20: frame {f_mesh20} ms", flush=True)

    def variant(name, grp, meshes=(), slices=False, **kw):
        s.show_only(list(meshes))
        s.set_slices_visible(slices)
        UsdGeom.Imageable(stage.GetPrimAtPath(grp)).MakeVisible()
        img, fms = shot(name, **kw)
        UsdGeom.Imageable(stage.GetPrimAtPath(grp)).MakeInvisible()
        s.set_slices_visible(False)
        ch = np.abs(img - empty).max(axis=2) > 12
        r = {"diff": round(float(np.abs(img - empty).mean()), 3), "frame_ms": fms, "changed_px": int(ch.sum()),
             "covers_silhouette": round(float((ch & sil).sum() / max(1, sil.sum())), 3),
             "outside_silhouette": round(float((ch & ~sil).sum() / max(1, ch.sum())), 3),
             "mean_rgb_changed": [round(float(x), 1) for x in (img[ch].mean(axis=0) if ch.any() else np.zeros(3))]}
        res["variants"][name] = r
        print(f"[i4c] {name}: {json.dumps(r)}", flush=True)

    variant("02_plain_5_volumes", "/World/Vol/plain_5")
    st.set("/rtx/index/compositeEnabled", True)
    for _ in range(30):
        s.app.update()
    s.show_only([])
    empty, f_empty2 = shot("02b_empty_composite_enabled")
    print(f"[i4c] empty frame with compositing enabled: {f_empty2} ms; /nvindex/compositeRenderingAvailable = {st.get('/nvindex/compositeRenderingAvailable')}", flush=True)
    s.show_only(ids)
    _, f_mesh2 = shot("02c_meshes_composite_enabled")
    print(f"[i4c] meshes top5 with compositing enabled: {f_mesh2} ms", flush=True)
    variant("03_colormap_composite_skip", "/World/Vol/cm_skip", settle=30)
    variant("04_xac_composite_skip", "/World/Vol/xac_skip", settle=30)
    variant("05_colormap_composite_skip_opacity0.25", "/World/Vol/cm_skip_half", settle=30)
    variant("06_colormap_composite_skip_smooth", "/World/Vol/cm_skip_smooth", settle=30)
    variant("07_composite_skip_with_slices", "/World/Vol/cm_skip", slices=True, settle=30)
    variant("08_composite_skip_top5_volume_next3_mesh", "/World/Vol/cm_skip", meshes=ids20[5:8], settle=30)
    variant("09_composite_skip_top20", "/World/Vol/cm_skip_top20", settle=30)
    s.frame_scene((-1.0, 0.6, 0.5))
    s.show_only([])
    empty, _ = shot("10_empty_iso2")
    variant("11_composite_skip_iso2_with_slices", "/World/Vol/cm_skip", slices=True, settle=30)
    s.frame_box(bb[:, 0].min(0), bb[:, 1].max(0))
    st.set("/rtx/index/compositeEnabled", False)
    for _ in range(30):
        s.app.update()
    s.show_only([])
    empty, _ = shot("12_empty_composite_disabled")
    variant("13_composite_skip_volumes_while_disabled", "/World/Vol/cm_skip")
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
