"""Headless Isaac Sim smoke test: boot Kit, render a lit mesh with RTX, save a PNG, report timings."""
import argparse
import json
import os
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out/smoke")
ap.add_argument("--frames", type=int, default=30)
ap.add_argument("--aa", type=int, default=1, help="0 off, 1 TAA, 2 FXAA, 3 DLSS, 4 RTXAA")
ap.add_argument("--renderer", default="RaytracedLighting")
ap.add_argument("--tag", default="smoke")
ap.add_argument("--rendermode", default="", help="force /rtx/rendermode after boot, e.g. RealTimePathTracing")
ap.add_argument("--spp", type=int, default=0, help="path tracing samples per frame (0 = leave default)")
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
res = {"ok": False, "tag": args.tag, "aa": args.aa, "renderer": args.renderer}

t0 = time.time()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 1280, "height": 720, "anti_aliasing": args.aa, "renderer": args.renderer})
res["boot_s"] = round(time.time() - t0, 2)
print(f"[i4c] kit booted in {res['boot_s']}s", flush=True)

try:
    import numpy as np
    import omni.kit.app
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, Usd, UsdGeom, UsdLux

    import carb.settings

    st = carb.settings.get_settings()
    # DLSS/NGX cannot be created on this aarch64 GPU stack: keep every DLSS-based feature off
    st.set("/rtx/post/aa/op", args.aa)
    if args.rendermode:
        st.set("/rtx/rendermode", args.rendermode)
    if args.spp:
        st.set("/rtx/pathtracing/spp", args.spp)
        st.set("/rtx/pathtracing/totalSpp", args.spp)
    res["ngx_enabled"] = st.get("/ngx/enabled")
    res["spp"] = st.get("/rtx/pathtracing/spp")
    for k in ("/rtx/post/dlss/enabled", "/rtx-transient/dlssg/enabled", "/rtx/newDenoiser/enabled", "/rtx/post/dlssrr/enabled"):
        st.set(k, False)
    res["rendermode"] = st.get("/rtx/rendermode")
    try:  # dump the live RTX settings tree so we can find the real DLSS / denoiser switches for this Kit build
        for root in ("/rtx", "/rtx-transient", "/renderer", "/ngx"):
            d = st.get_settings_dictionary(root)
            if d is not None:
                with open(os.path.join(args.out, f"settings{root.replace('/', '_')}.json"), "w") as f:
                    json.dump(d.get_dict(), f, indent=1, default=str, sort_keys=True)
    except Exception as e:
        print("[i4c] settings dump failed:", repr(e), flush=True)
    kit = omni.kit.app.get_app()
    res["kit_version"] = kit.get_build_version()
    em = kit.get_extension_manager()
    exts = em.get_extensions()
    want = ("volume", "vdb", "livestream", "webrtc", "index", "flow", "warp", "replicator.core")
    res["extensions"] = sorted(
        f"{e['id']}{' [on]' if e.get('enabled') else ''}" for e in exts if any(w in e["id"].lower() for w in want)
    )
    print("[i4c] relevant extensions:", *res["extensions"], sep="\n  ", flush=True)

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    # a blobby mesh (subdivided sphere stand-ins) to exercise RTX
    rng = np.random.default_rng(0)
    for i in range(200):
        s = UsdGeom.Sphere.Define(stage, f"/World/s{i}")
        s.GetRadiusAttr().Set(float(rng.uniform(0.1, 0.4)))
        UsdGeom.XformCommonAPI(s.GetPrim()).SetTranslate(Gf.Vec3d(*rng.uniform(-3, 3, 3).tolist()))
        s.GetDisplayColorAttr().Set([Gf.Vec3f(*rng.uniform(0.2, 1, 3).tolist())])
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.GetIntensityAttr().Set(1000.0)
    cam = UsdGeom.Camera.Define(stage, "/World/Cam")
    UsdGeom.XformCommonAPI(cam.GetPrim()).SetTranslate(Gf.Vec3d(0, 0, 14))

    rp = rep.create.render_product("/World/Cam", (1280, 720))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach([rp])

    t = time.time()
    rep.orchestrator.step()
    res["first_frame_s"] = round(time.time() - t, 2)
    t = time.time()
    for _ in range(args.frames):
        rep.orchestrator.step()
    dt = (time.time() - t) / args.frames
    res["frame_ms"] = round(dt * 1000, 1)
    img = np.asarray(ann.get_data())
    res["image_shape"] = list(img.shape)
    res["image_mean"] = float(img[..., :3].mean()) if img.size else 0.0
    res["image_std"] = float(img[..., :3].std()) if img.size else 0.0
    try:
        from PIL import Image

        Image.fromarray(img[..., :3].astype("uint8")).save(os.path.join(args.out, f"{args.tag}.png"))
    except Exception as e:  # PIL missing: dump raw
        np.save(os.path.join(args.out, f"{args.tag}.npy"), img)
        res["png_error"] = repr(e)
    res["ok"] = bool(img.size and res["image_std"] > 1.0)
except Exception:
    res["error"] = traceback.format_exc()
    print(res["error"], flush=True)
finally:
    with open(os.path.join(args.out, f"{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[i4c] RESULT", json.dumps({k: v for k, v in res.items() if k != "extensions"}), flush=True)
    app.close()
