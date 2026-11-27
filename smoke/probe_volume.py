"""Probe native RTX volume support in this Kit build: NanoVDB written by Warp -> UsdVol.Volume -> render.
Reports what exists (APIs, MDL volume materials) and whether a volume prim changes the rendered image."""
import glob
import inspect
import json
import os
import sys
import time
import traceback

OUT = sys.argv[1] if len(sys.argv) > 1 else "out/volprobe"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.sim import KIT_FLAGS  # noqa: E402

extra = [x for x in sys.argv[2:] if x.startswith("--/")]
sys.argv = sys.argv[:1] + KIT_FLAGS + extra
from isaacsim import SimulationApp  # noqa: E402

RENDERER = os.environ.get("I4C_RENDERER", "RaytracedLighting")
app = SimulationApp({"headless": True, "width": 960, "height": 540, "anti_aliasing": 0, "renderer": RENDERER})
res = {"renderer": RENDERER, "flags": extra}
try:
    import numpy as np
    import warp as wp

    print("[i4c] warp", wp.__version__, "from", os.path.dirname(wp.__file__)[-70:], flush=True)
    for m in ("load_from_numpy", "save_to_nvdb", "load_from_nvdb", "allocate_by_tiles"):
        f = getattr(wp.Volume, m, None)
        print(f"[i4c] wp.Volume.{m}:", str(inspect.signature(f))[:200] if f else "MISSING", flush=True)
    for mod in ("pyopenvdb", "openvdb", "omni.volume", "omni.index", "omni.index.libs"):
        try:
            mm = __import__(mod, fromlist=["x"])
            print(f"[i4c] import {mod}: ok  {[n for n in dir(mm) if not n.startswith('_')][:25]}", flush=True)
        except Exception as e:
            print(f"[i4c] import {mod}: {type(e).__name__} {str(e)[:100]}", flush=True)
    import isaacsim

    root = os.path.dirname(isaacsim.__file__)
    mdls = [p for p in glob.glob(os.path.join(root, "**", "*.mdl"), recursive=True) if "olum" in os.path.basename(p)]
    print("[i4c] volume-ish MDL files:", [p.replace(root, "")[-90:] for p in mdls[:15]], flush=True)

    # --- a soft blob as a NanoVDB density grid, 1 unit across
    n = 96
    g = np.linspace(-1, 1, n, dtype=np.float32)
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    dens = np.clip(1.2 - np.sqrt(xx * xx + yy * yy + zz * zz) - 0.25 * np.sin(8 * xx) * np.sin(8 * yy), 0, 1).astype(np.float32)
    nvdb = os.path.join(OUT, "blob.nvdb")
    try:
        vol = wp.Volume.load_from_numpy(dens, min_world=(-1.0, -1.0, -1.0), voxel_size=2.0 / n, bg_value=0.0, device="cuda:0")
        vol.save_to_nvdb(nvdb)
        res["nvdb_bytes"] = os.path.getsize(nvdb)
        print("[i4c] wrote", nvdb, res["nvdb_bytes"], "bytes; grid info:", str(vol.get_grid_info())[:200], flush=True)
    except Exception:
        print("[i4c] nvdb write failed:\n" + traceback.format_exc()[-800:], flush=True)

    vdb = os.path.join(OUT, "blob.vdb")
    try:                                    # IndeX rejects Warp's NanoVDB version; let Kit convert from OpenVDB instead
        import openvdb

        grid = openvdb.FloatGrid()
        grid.copyFromArray(np.ascontiguousarray(dens.transpose(2, 1, 0)))
        grid.transform = openvdb.createLinearTransform(voxelSize=2.0 / n)
        grid.name = "density"
        openvdb.write(vdb, grids=[grid])
        res["vdb_bytes"] = os.path.getsize(vdb)
        print("[i4c] wrote", vdb, res["vdb_bytes"], "bytes", flush=True)
        nvdb = vdb
    except Exception:
        print("[i4c] vdb write failed:\n" + traceback.format_exc()[-600:], flush=True)

    import carb.settings
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, UsdVol

    st = carb.settings.get_settings()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdLux.DomeLight.Define(stage, "/World/Dome").GetIntensityAttr().Set(1000.0)
    cam = UsdGeom.Camera.Define(stage, "/World/Cam")
    UsdGeom.XformCommonAPI(cam.GetPrim()).SetTranslate(Gf.Vec3d(0, 0, 8))
    rp = rep.create.render_product("/World/Cam", (960, 540))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach([rp])
    rep.orchestrator.set_capture_on_play(True)
    omni.timeline.get_timeline_interface().play()

    def grab(nf=12):
        for _ in range(nf):
            app.update()
        return np.asarray(ann.get_data())[..., :3].astype(np.float32)

    def save(img, name):
        from PIL import Image

        Image.fromarray(img.astype("uint8")).save(os.path.join(OUT, name))

    empty = grab(30)
    if os.path.isfile(nvdb):
        v = UsdVol.Volume.Define(stage, "/World/Vol")
        a = UsdVol.OpenVDBAsset.Define(stage, "/World/Vol/density")
        a.CreateFilePathAttr(Sdf.AssetPath(nvdb))
        a.CreateFieldNameAttr("density")
        v.CreateFieldRelationship("density", a.GetPath())
        img = grab(40)
        res["plain_volume_diff"] = round(float(np.abs(img - empty).mean()), 3)
        save(img, f"vol_plain_{RENDERER}.png")
        print("[i4c] UsdVol.Volume (no material): image diff vs empty =", res["plain_volume_diff"], flush=True)
        try:                                # bind Kit's volume material
            import omni.kit.commands

            omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniVolumeDensity.mdl", mtl_name="OmniVolumeDensity",
                                      mtl_path="/World/Looks/VolMat")
            mat = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/VolMat"))
            UsdShade.MaterialBindingAPI.Apply(v.GetPrim()).Bind(mat)
            img = grab(60)
            res["with_material_diff"] = round(float(np.abs(img - empty).mean()), 3)
            save(img, f"vol_material_{RENDERER}.png")
            print("[i4c] + OmniVolumeDensity material: image diff vs empty =", res["with_material_diff"], flush=True)
        except Exception:
            print("[i4c] material bind failed:\n" + traceback.format_exc()[-600:], flush=True)
        for key, val in (("/rtx/index/compositeEnabled", True), ("/rtx/pathtracing/ptvol/enabled", True)):
            st.set(key, val)
            img = grab(60)
            d = round(float(np.abs(img - empty).mean()), 3)
            res[key] = d
            save(img, f"vol_{key.strip('/').replace('/', '_')}_{RENDERER}.png")
            print(f"[i4c] + {key}={val}: image diff vs empty = {d}", flush=True)
    res["ok"] = True
except Exception:
    res["error"] = traceback.format_exc()
    print(res["error"], flush=True)
finally:
    print("[i4c] RESULT", json.dumps(res), flush=True)
    app.close()
