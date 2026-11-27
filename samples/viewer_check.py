"""What the browser viewer does, without a browser: fetch the page, then the calls it makes (ids sent as strings,
direction + zoom, inline JPEG replies) while orbiting. Saves a few frames and prints per-call times.
    python samples/viewer_check.py <out dir> [url, default http://127.0.0.1:8765]"""
import math
import os
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.client import Client  # noqa: E402

out = sys.argv[1]
url = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("I4C_URL", "http://127.0.0.1:8765")
os.makedirs(out, exist_ok=True)
page = urllib.request.urlopen(url + "/", timeout=10).read().decode()
print(f"[viewer] GET / -> {len(page)} bytes, title present: {'<title>isaac4connectome viewer</title>' in page}", flush=True)
c = Client(url)
info = c.call("scene_info")
ns = c.call("list_neurons", limit=300)["neurons"]
ids = [str(n["id"]) for n in ns[:5]]
print(f"[viewer] scene {info['scene']}, {len(ns)} neurons listed, selection {ids}", flush=True)


def direction(az, el):
    a, e = math.radians(az), math.radians(el)
    return [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]


def frame(cmd, name, **kw):
    t = time.perf_counter()
    data, res = c.call_image(cmd, save=False, fmt="jpg", **kw)
    ms = (time.perf_counter() - t) * 1000
    if name:
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
    return ms, len(data), res


c.call_image("render_volume", save=False, ids=ids, slices=True)          # first call loads the volume renderer
times = []
for k in range(120):                                                      # one orbit, as a drag would produce
    ms, n, _ = frame("render_volume", f"orbit_{k:03d}.jpg" if k % 40 == 0 else None, ids=ids, slices=True, quality=85,
                     direction=direction(-45 - 3 * k, 26.3), zoom=1.0)
    times.append(ms)
print(f"[viewer] orbit, 120 fast-view frames on one connection: median {statistics.median(times):.1f} ms, "
      f"p95 {sorted(times)[113]:.1f} ms, max {max(times):.1f} ms -> {1000 / statistics.median(times):.0f} frames/s on the host itself", flush=True)
for z in (0.5, 2.0, 4.0):
    ms, n, res = frame("render_volume", f"zoom_{z:g}.jpg", ids=ids, slices=True, direction=direction(-45, 26.3), zoom=z)
    print(f"[viewer] fast view zoom {z:g}: {ms:.1f} ms, {n} bytes", flush=True)
ms, n, res = frame("render_volume", "all_em_slices.jpg", ids=None, slices=True, direction=direction(30, 40), zoom=1.0)
print(f"[viewer] fast view, all neurons: {ms:.1f} ms", flush=True)
for z in (1.0, 2.0):
    ms, n, res = frame("render", f"rtx_zoom_{z:g}.jpg", ids=ids, slices=True, synapses=False, accum=4, quality=92,
                       direction=direction(-45, 26.3), zoom=z)
    print(f"[viewer] RTX refine zoom {z:g}: {ms:.1f} ms, {n} bytes", flush=True)
t = time.perf_counter()
c.call("set_slice", axis="z", index=int(info["shape_zyx"][0] * 0.25))
print(f"[viewer] set_slice: {(time.perf_counter() - t) * 1000:.1f} ms", flush=True)
ms, n, res = frame("render_volume", "slice_moved.jpg", ids=ids, slices=True, direction=direction(-45, 26.3))
c.call("set_slice", axis="z", index=int(info["slices_index"]["z"]))
i = c.call("neuron_info", id=ids[0])
k = c.call("contacts", id=ids[0], top=3)
print(f"[viewer] neuron_info / contacts with a string id: volume {i['volume_um3']} um3, {k['n_partners']} partners", flush=True)
print("[viewer] API check done", flush=True)
