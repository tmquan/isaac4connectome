"""The viewer's local preview in a real browser engine (headless Chromium through Playwright; WebGL runs on the
CPU there, so frame rates are a lower bound and say nothing about a laptop's GPU).

  1. every mode: the page's own drawing against the server's frame of the same view (silhouettes; ?selfcheck=1)
  2. a real mouse drag and wheel in the default mode: frames drawn locally, server frames requested meanwhile,
     time from releasing the mouse to the server's frame
  3. reload: the geometry comes from the browser cache (the server counts no new data reply)
  5. with I4C_PW_GPU=1: the same local drawing through the host's GPU, for a frame rate on real graphics hardware
  4. frame-by-frame fallback (local preview off): bytes of a draft frame and of a full frame

    <playwright venv>/bin/python samples/viewer_local_check.py <out dir>      (server on $I4C_URL)
"""
import json
import os
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

URL = os.environ.get("I4C_URL", "http://127.0.0.1:8765")
out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
res, bad = {}, 0


def status():
    req = urllib.request.Request(URL + "/call", json.dumps({"cmd": "status"}).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["result"]


def stats(pg):
    return pg.evaluate("() => window.I4C.stats()")


def wait(pg, js, timeout=180):
    pg.wait_for_function(js, timeout=timeout * 1000)


with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    ctx = b.new_context(viewport={"width": 1600, "height": 900})
    errors = []

    def page():
        pg = ctx.new_page()
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        return pg

    # 1. local drawing against the server's frame
    res["selfcheck"] = []
    for name, q, floor in (("mesh", "mode=mesh", 0.85), ("voxels", "mode=seg", 0.80), ("blobs", "mode=blobs", 0.95),
                           ("skeleton", "mode=skeleton", 0.85), ("skeleton_thin", "mode=skeleton&thin=1", 0.60)):
        pg = page()
        pg.goto(f"{URL}/?selfcheck=1&slices=0&{q}")
        try:
            wait(pg, "() => window.I4C_CHECK")
            c = pg.evaluate("() => window.I4C_CHECK")
            ok = c["iou"] >= floor
            st = stats(pg)
            print(f"[page] {name:13s}: local drawing vs server frame, silhouette IoU {c['iou']:.3f} (server covered {c['server_covered']:.3f}, "
                  f"local outside {c['local_outside']:.3f}; {c['local_px']} / {c['server_px']} px), {'OK' if ok else 'FAIL (floor %.2f)' % floor}; {st['note']}")
            res["selfcheck"].append({"name": name, **c, "ok": ok, "note": st["note"], "server_frame": st["still"]})
            bad += not ok
            pg.evaluate("() => { window.I4C.S.refine = false; window.I4C.S.seq++; document.getElementById('view').style.visibility = 'hidden'; }")
            pg.screenshot(path=os.path.join(out_dir, f"local_{name}.png"))                 # what this computer draws
            pg.evaluate("() => { document.getElementById('view').style.visibility = 'visible'; }")
            pg.screenshot(path=os.path.join(out_dir, f"server_{name}.png"))                # the server's frame, same view
        except Exception as e:
            bad += 1
            print(f"[page] {name}: FAIL {str(e)[:200]} | stats {json.dumps(stats(pg))[:300]} | errors {errors[-3:]}")
        pg.close()

    # 2. real mouse input in the default mode, slices on; a fresh browser profile, so nothing is cached yet
    ctx.close()
    ctx = b.new_context(viewport={"width": 1600, "height": 900})
    pg = page()
    d0 = status()["data_replies"]
    t0 = time.time()
    pg.goto(URL + "/")
    wait(pg, "() => window.I4C.localReady()")
    t_geo = time.time() - t0
    wait(pg, "() => window.I4C.stats().shown === 'image'")
    t_still = time.time() - t0
    first = stats(pg)
    d1 = status()["data_replies"]
    print(f"[page] first visit (empty browser cache): {d1 - d0} data replies from the server")
    print(f"[page] default page: mode {pg.evaluate('() => window.I4C.S.mode')}, local geometry ready {t_geo:.2f} s after navigation, server frame shown at {t_still:.2f} s; {first['note']}; {first['text']}")
    pg.screenshot(path=os.path.join(out_dir, "page_default_rest.png"))
    box = pg.locator("#stage").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    before, f0 = status()["renders"], stats(pg)["frames"]
    pg.mouse.move(cx, cy)
    pg.mouse.down()
    t = time.time()
    for i in range(60):
        pg.mouse.move(cx + 4 * (i + 1), cy + (i % 20) - 10)
        pg.wait_for_timeout(16)
    mid = stats(pg)
    pg.screenshot(path=os.path.join(out_dir, "page_default_drag.png"))
    drag_s = time.time() - t
    during = status()["renders"] - before
    pg.mouse.up()
    t = time.time()
    wait(pg, "() => window.I4C.stats().shown === 'image'")
    rest_s = time.time() - t
    after = stats(pg)
    ok = mid["shown"] == "local" and during == 0 and mid["frames"] > f0 + 5
    bad += not ok
    print(f"[page] mouse drag {drag_s:.2f} s: shown '{mid['shown']}', {mid['frames'] - f0} frames drawn locally ({mid['tris']:.0f} triangles), "
          f"server frames requested during the drag: {during}; server frame {rest_s:.2f} s after release ({after['text']}); {'OK' if ok else 'FAIL'}")
    res["drag"] = {"seconds": drag_s, "local_frames": mid["frames"] - f0, "server_frames_during": during, "rest_to_server_frame_s": rest_s, "after": after, "ok": ok}
    pg.screenshot(path=os.path.join(out_dir, "page_default_after_drag.png"))
    z0 = pg.evaluate("() => window.I4C.S.zoom")
    pg.mouse.wheel(0, -400)
    pg.wait_for_timeout(100)
    z1, sh = pg.evaluate("() => window.I4C.S.zoom"), stats(pg)["shown"]
    wait(pg, "() => window.I4C.stats().shown === 'image'")
    print(f"[page] wheel: zoom {z0:.2f} -> {z1:.2f}, shown '{sh}' right after, then the server frame again")
    bad += not (z1 > z0)
    pg.screenshot(path=os.path.join(out_dir, "page_default_zoom.png"))
    # slice slider: the local section follows, then the server's frame
    pg.evaluate("() => { const s = document.getElementById('sz'); s.value = Math.round(s.max * 0.25); s.dispatchEvent(new Event('input')); }")
    wait(pg, "() => { const sl = window.I4C.G.slice.z; return sl && sl.key && sl.key.endsWith('|' + document.getElementById('sz').value); }")
    wait(pg, "() => window.I4C.stats().shown === 'image'")
    pg.screenshot(path=os.path.join(out_dir, "page_default_slice.png"))
    zi = pg.evaluate("() => document.getElementById('sz').value")
    print(f"[page] z slider moved to {zi}: local section loaded, server frame shown")
    # all neurons
    t = time.time()
    pg.click("#all")
    wait(pg, "() => window.I4C.localReady() && window.I4C.S.ids.length === 0")
    t_all = time.time() - t
    wait(pg, "() => window.I4C.stats().shown === 'image'", 300)
    al = stats(pg)
    print(f"[page] all neurons: local geometry ready after {t_all:.2f} s; {al['note']}; {al['text']}")
    res["all"] = {"ready_s": t_all, **al}
    pg.screenshot(path=os.path.join(out_dir, "page_all_rest.png"))

    # 3. reload: geometry from the browser cache
    pg.click("#top5")
    wait(pg, "() => window.I4C.localReady() && window.I4C.S.ids.length === 5")
    wait(pg, "() => window.I4C.stats().shown === 'image'")
    d2 = status()["data_replies"]
    t0 = time.time()
    pg.reload()
    wait(pg, "() => window.I4C.localReady()")
    t_geo2 = time.time() - t0
    wait(pg, "() => window.I4C.stats().shown === 'image' && ['x', 'y', 'z'].every((a) => window.I4C.G.slice[a] && window.I4C.G.slice[a].key)")
    again, d3 = stats(pg), status()["data_replies"]
    ok = d3 == d2
    bad += not ok
    print(f"[page] reload: local geometry ready {t_geo2:.2f} s after navigation (first visit {t_geo:.2f} s); data replies from the server during the reload: {d3 - d2} "
          f"(meshes and three sections came from the browser cache: {'OK' if ok else 'FAIL'}); {again['note']}")
    res["cache"] = {"data_replies_first_visit": d1 - d0, "data_replies_reload": d3 - d2}
    res["first_visit"] = {"geometry_ready_s": t_geo, "server_frame_s": t_still, **first}
    res["reload"] = {"geometry_ready_s": t_geo2, **again}
    pg.close()

    # 4. fallback: every frame from the server (local preview off)
    res["stream"] = []
    for name, q in (("mesh", "mode=mesh"), ("voxels", "mode=seg"), ("EM volume", "mode=em"), ("skeleton", "mode=skeleton"), ("blobs", "mode=blobs")):
        pg = page()
        pg.goto(f"{URL}/?local=0&rotate=1&stop=40&{q}")
        try:
            wait(pg, "() => window.I4C.S.frames >= 38")
            draft = stats(pg)["still"]
            wait(pg, "() => (window.I4C.stats().still || {}).label && window.I4C.stats().still.label.endsWith('from the server')")
            full = stats(pg)["still"]
            print(f"[page] local preview off, {name:9s}: moving '{draft['label']}' {draft['kB']} kB (server {draft['server_ms']:.1f} ms); "
                  f"at rest '{full['label']}' {full['kB']} kB (server {full['server_ms']:.1f} ms)")
            res["stream"].append({"name": name, "draft": draft, "full": full})
        except Exception as e:
            bad += 1
            print(f"[page] stream {name}: FAIL {str(e)[:200]} | {json.dumps(stats(pg))[:300]}")
        pg.close()
    b.close()

    # 5. the same drawing on real graphics hardware (the host's GPU through EGL), auto-rotating for 4 s
    if os.environ.get("I4C_PW_GPU") == "1":
        b = p.chromium.launch(headless=True, args=["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"])
        ctx = b.new_context(viewport={"width": 1600, "height": 900})
        res["gpu"] = []
        for name, q, click in (("mesh, top 5", "mode=mesh", None), ("mesh, all neurons", "mode=mesh", "#all"), ("blobs, all neurons", "mode=blobs", "#all"),
                               ("skeleton, all neurons", "mode=skeleton", "#all")):
            pg = page()
            pg.goto(f"{URL}/?refine=0&{q}")
            try:
                wait(pg, "() => window.I4C.localReady()")
                if click:
                    pg.click(click)
                    wait(pg, "() => window.I4C.localReady() && window.I4C.S.ids.length === 0")
                gpu = pg.evaluate("() => { const g = window.I4C.GL.gl, e = g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); }")
                pg.evaluate("() => { window.I4C.S.rotate = true; }")
                pg.wait_for_timeout(1500)
                f0, t0 = stats(pg)["frames"], time.time()
                pg.wait_for_timeout(4000)
                st = stats(pg)
                fps = (st["frames"] - f0) / (time.time() - t0)
                print(f"[page] GPU drawing ({gpu[:60]}), {name:22s}: {st['tris']:.0f} triangles, {fps:.0f} frames per second while rotating (headless Chromium caps at 60)")
                res["gpu"].append({"name": name, "renderer": gpu, "triangles": st["tris"], "fps": fps})
            except Exception as e:
                print(f"[page] GPU drawing {name}: FAIL {str(e)[:200]}")
            pg.close()
        b.close()
if errors:
    print(f"[page] console errors: {len(errors)}; first: {errors[0][:300]}")
res["console_errors"] = errors[:20]
with open(os.path.join(out_dir, "viewer_local.json"), "w") as f:
    json.dump(res, f, indent=1)
print(f"[page] {'OK' if not bad and not errors else 'FAILED: %d checks, %d console errors' % (bad, len(errors))}")
sys.exit(1 if bad or errors else 0)
