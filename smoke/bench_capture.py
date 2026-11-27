"""Measure real render + capture latency in Isaac Sim (the smoke test's orchestrator.step() timing is dominated
by Replicator overhead, not rendering). Unknown --/key=value args are forwarded to Kit."""
import argparse
import json
import os
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out/bench")
ap.add_argument("--tag", default="bench")
ap.add_argument("--renderer", default="RaytracedLighting")
ap.add_argument("--spp", type=int, default=0)
ap.add_argument("--res", default="1280x720")
ap.add_argument("--nprims", type=int, default=2000)
args, _ = ap.parse_known_args()
W, H = (int(x) for x in args.res.split("x"))
os.makedirs(args.out, exist_ok=True)
res = {"ok": False, "tag": args.tag, "res": args.res, "nprims": args.nprims}

t0 = time.time()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": W, "height": H, "anti_aliasing": 0, "renderer": args.renderer})
res["boot_s"] = round(time.time() - t0, 2)

try:
    import carb.settings
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux

    st = carb.settings.get_settings()
    if args.spp:
        st.set("/rtx/pathtracing/spp", args.spp)
        st.set("/rtx/pathtracing/totalSpp", args.spp)
    res["rendermode"] = st.get("/rtx/rendermode")
    res["ngx"] = st.get("/ngx/enabled")

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    rng = np.random.default_rng(0)
    for i in range(args.nprims):
        s = UsdGeom.Sphere.Define(stage, f"/World/s{i}")
        s.GetRadiusAttr().Set(float(rng.uniform(0.05, 0.2)))
        UsdGeom.XformCommonAPI(s.GetPrim()).SetTranslate(Gf.Vec3d(*rng.uniform(-3, 3, 3).tolist()))
        s.GetDisplayColorAttr().Set([Gf.Vec3f(*rng.uniform(0.2, 1, 3).tolist())])
    UsdLux.DomeLight.Define(stage, "/World/Dome").GetIntensityAttr().Set(1000.0)
    cam = UsdGeom.Camera.Define(stage, "/World/Cam")
    xf = UsdGeom.XformCommonAPI(cam.GetPrim())
    xf.SetTranslate(Gf.Vec3d(0, 0, 14))

    rp = rep.create.render_product("/World/Cam", (W, H))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach([rp])

    def grab():
        a = np.asarray(ann.get_data())
        return a[..., :3].astype(np.int16) if a.size else None

    for _ in range(30):  # warm up shaders / BVH
        app.update()

    # 1) raw app.update() rate with the render product attached
    n = 100
    t = time.time()
    for _ in range(n):
        app.update()
    res["update_ms"] = round((time.time() - t) / n * 1000, 2)

    # 2) update + CPU readback every frame
    t = time.time()
    for _ in range(n):
        app.update()
        grab()
    res["update_readback_ms"] = round((time.time() - t) / n * 1000, 2)

    # 3) camera-move -> new image latency (what an agent's render_view call costs), per capture path
    def move_test(advance, max_frames=12, reps=8):
        lat, need, hit = [], [], 0
        for _ in range(reps):
            before = grab()
            xf.SetTranslate(Gf.Vec3d(float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2)), 14))
            t = time.time()
            f = 0
            changed = False
            while f < max_frames and not changed:
                advance()
                f += 1
                now = grab()
                changed = before is not None and now is not None and float(np.abs(now - before).mean()) > 0.5
            lat.append((time.time() - t) * 1000)
            need.append(f)
            hit += int(changed)
        return {"ms": round(float(np.median(lat)), 1), "frames": int(np.median(need)), "changed": f"{hit}/{reps}"}

    res["move_update"] = move_test(app.update)
    try:
        res["move_step_rt1"] = move_test(lambda: rep.orchestrator.step(rt_subframes=1), max_frames=3)
    except Exception as e:
        res["move_step_rt1"] = repr(e)[:100]
    try:  # annotators refresh every frame while the timeline plays with capture-on-play
        import omni.timeline

        rep.orchestrator.set_capture_on_play(True)
        tl = omni.timeline.get_timeline_interface()
        tl.play()
        for _ in range(10):
            app.update()
        res["move_play"] = move_test(app.update)
        t = time.time()
        for _ in range(50):
            app.update()
            grab()
        res["play_update_readback_ms"] = round((time.time() - t) / 50 * 1000, 2)
        tl.stop()
    except Exception as e:
        res["move_play"] = repr(e)[:100]

    # 4) Replicator orchestrator.step variants, for comparison
    for name, kw in (("step_default_ms", {}), ("step_rt1_ms", {"rt_subframes": 1})):
        try:
            t = time.time()
            for _ in range(5):
                rep.orchestrator.step(**kw)
            res[name] = round((time.time() - t) / 5 * 1000, 1)
        except Exception as e:
            res[name] = repr(e)[:80]

    img = grab()
    res["image_std"] = float(img.std()) if img is not None else 0.0
    from PIL import Image

    Image.fromarray(img.astype("uint8")).save(os.path.join(args.out, f"{args.tag}.png"))
    res["ok"] = res["image_std"] > 1.0
except Exception:
    res["error"] = traceback.format_exc()
    print(res["error"], flush=True)
finally:
    with open(os.path.join(args.out, f"{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[i4c] RESULT", json.dumps(res), flush=True)
    app.close()
