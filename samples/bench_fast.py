"""Where the time of one fast view (render_volume) goes, measured from the client side against a running server.

    python samples/bench_fast.py [--scene cremi3d:A] [--n 100] [--report out.json]

Transports compared (same server, same views):
  legacy     new TCP connection per call, image written to disk, JSON reply with the path (how job 13 measured)
  legacy+get the same plus a second request that downloads the image (what a remote agent or the MCP server paid)
  keepalive  one persistent connection, image written to disk, JSON reply
  inline     one persistent connection, image bytes in the reply, nothing written to disk (needs server api >= 2)
  inline-raw   the same with fmt="raw": RGB bytes, no encoding (for a client on the same machine)
  inline-nvjpg the same with fmt="nvjpg": JPEG encoded on the GPU
Each is run back-to-back and "spaced" (a random pause of 0.6-1.8 x --pause between calls, as when an agent
thinks; random so that calls do not lock onto the server's idle-frame rhythm): a spaced call can land while the
GPU is busy with an idle RTX frame.
"""
import argparse
import http.client
import json
import os
import random
import statistics as st
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="cremi3d:A")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--spaced", type=int, default=40)
ap.add_argument("--pause", type=float, default=0.25)
ap.add_argument("--report", default="")
ap.add_argument("--tag", default="")
a = ap.parse_args()
URL = (os.environ.get("I4C_URL") or "http://127.0.0.1:8765").rstrip("/")
u = urllib.parse.urlparse(URL)
VIEWS = ["iso", "iso2", "front", "side"]
random.seed(7)


def legacy(cmd, **args):
    req = urllib.request.Request(URL + "/call", data=json.dumps({"cmd": cmd, "args": args}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    if not out.get("ok"):
        raise RuntimeError(out.get("error", "error") + "\n" + out.get("trace", ""))
    return out["result"]


def legacy_get(path):
    with urllib.request.urlopen(URL + "/image?path=" + urllib.parse.quote(path), timeout=120) as r:
        return r.read()


class Keep:
    """One persistent HTTP/1.1 connection (reconnects by itself when the server closes it)."""

    def __init__(self):
        self.c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)

    def post(self, body):
        data = json.dumps(body).encode()
        for attempt in (0, 1):
            try:
                self.c.request("POST", "/call", body=data, headers={"Content-Type": "application/json"})
                r = self.c.getresponse()
                return r, r.read()
            except (http.client.HTTPException, ConnectionError, BrokenPipeError):
                self.c.close()
                if attempt:
                    raise

    def call(self, cmd, **args):
        _, raw = self.post({"cmd": cmd, "args": args})
        out = json.loads(raw)
        if not out.get("ok"):
            raise RuntimeError(out.get("error", "error") + "\n" + out.get("trace", ""))
        return out["result"]

    def inline(self, cmd, **args):
        r, raw = self.post({"cmd": cmd, "args": args, "inline": True})
        if r.getheader("X-I4C-Result") is None:
            raise RuntimeError("no inline image: " + raw[:300].decode("utf8", "replace"))
        out = json.loads(r.getheader("X-I4C-Result"))
        return raw, dict(out["result"], ms=out["ms"])


def stats(xs):
    xs = sorted(xs)
    return {"median": round(st.median(xs), 2), "mean": round(st.fmean(xs), 2), "p95": round(xs[int(0.95 * (len(xs) - 1))], 2),
            "min": round(xs[0], 2), "max": round(xs[-1], 2), "n": len(xs)}


status = legacy("status")
api = int(status.get("api", 1))
print(f"server api={api} idle_s={status.get('idle_s')} encoder={status.get('encoder')} scene={status.get('scene')}", flush=True)
ds, name = a.scene.split(":", 1)
info = legacy("load_scene", dataset=ds, name=name)
ids = [n["id"] for n in legacy("list_neurons", limit=5)["neurons"]]
keep = Keep()
report = {"tag": a.tag, "scene": info["scene"], "api": api, "status": {k: status.get(k) for k in ("idle_s", "encoder", "resolution")}, "rows": []}
SCEN = {"seg all": {}, "seg top5 + slices + synapses": {"ids": ids, "slices": True, "synapses": True}}
for i in range(8):                                                # warm up: volume upload, kernel build, both scenarios
    r0 = legacy("render_volume", view=VIEWS[i % 4], name="bench", **(list(SCEN.values())[i % 2]))
print("stage keys in a reply:", sorted(k for k in r0 if k.endswith("_ms") or k == "ms"), flush=True)


def one(transport, view, kw):
    """-> (client ms, server reply dict, image bytes or 0)"""
    t = time.perf_counter()
    nbytes = 0
    if transport == "legacy":
        r = legacy("render_volume", view=view, name="bench", **kw)
    elif transport == "legacy+get":
        r = legacy("render_volume", view=view, name="bench", **kw)
        nbytes = len(legacy_get(r["path"]))
    elif transport == "keepalive":
        r = keep.call("render_volume", view=view, name="bench", **kw)
    else:                                                         # inline, inline-raw, inline-nvjpg
        fmt = transport.split("-")[1] if "-" in transport else "jpg"
        img, r = keep.inline("render_volume", view=view, name="bench", save=False, fmt=fmt, **kw)
        nbytes = len(img)
    return (time.perf_counter() - t) * 1000, r, nbytes


transports = ["legacy", "legacy+get", "keepalive"] + (["inline", "inline-raw", "inline-nvjpg"] if api >= 2 else [])
if api >= 2:                                                      # first GPU-JPEG call imports torch: keep it out of the timings
    shots = os.path.join(os.path.dirname(a.report) or ".", "formats")
    os.makedirs(shots, exist_ok=True)
    kw5 = {"ids": ids, "slices": True, "synapses": True}
    for fmt in ("nvjpg", "jpg", "raw"):
        data, r0 = keep.inline("render_volume", name="bench", save=False, fmt=fmt, **kw5)
        print(f"{fmt} reply:", {k: r0.get(k) for k in ("format", "encoder", "bytes", "encode_ms", "width", "height")}, flush=True)
        with open(os.path.join(shots, f"top5_{fmt}." + ("rgb" if fmt == "raw" else "jpg")), "wb") as f:
            f.write(data)
for scen, kw in SCEN.items():
    print(f"\n--- {scen} ---", flush=True)
    for pacing, n, pause in (("back-to-back", a.n, 0.0), ("spaced", a.spaced, a.pause)):
        for tr in transports:
            cl, srv, stage = [], [], {}
            nb = 0
            for i in range(n):
                if pause:
                    time.sleep(pause * random.uniform(0.6, 1.8))
                ms, r, nbytes = one(tr, VIEWS[i % 4], kw)
                cl.append(ms)
                srv.append(r["ms"])
                nb = nbytes or nb
                for k, v in r.items():
                    if k.endswith("_ms"):
                        stage.setdefault(k, []).append(v)
            row = {"scenario": scen, "pacing": pacing, "transport": tr, "client_ms": stats(cl), "server_ms": stats(srv),
                   "stages_median_ms": {k: round(st.median(v), 2) for k, v in stage.items()}, "image_bytes": nb}
            report["rows"].append(row)
            c, s = row["client_ms"], row["server_ms"]
            print(f"  {pacing:<12s} {tr:<12s} client median {c['median']:6.2f}  mean {c['mean']:6.2f}  p95 {c['p95']:6.2f}  max {c['max']:7.2f} ms"
                  f" | in server {s['median']:5.2f} | {' '.join(f'{k[:-3]}={v}' for k, v in row['stages_median_ms'].items())}", flush=True)

# small queries on the same connection, for the transport floor
for tr, fn in (("legacy", legacy), ("keepalive", keep.call)):
    xs = []
    for i in range(a.n):
        t = time.perf_counter()
        fn("scene_info")
        xs.append((time.perf_counter() - t) * 1000)
    s = stats(xs)
    report["rows"].append({"scenario": "scene_info", "pacing": "back-to-back", "transport": tr, "client_ms": s})
    print(f"  scene_info   {tr:<12s} client median {s['median']:6.2f}  mean {s['mean']:6.2f}  p95 {s['p95']:6.2f}  max {s['max']:7.2f} ms", flush=True)
# an RTX frame for reference (what an idle frame costs the main loop)
xs = []
for i in range(12):
    t = time.perf_counter()
    keep.call("render", view=VIEWS[i % 4], accum=1, name="bench_rtx")
    xs.append((time.perf_counter() - t) * 1000)
s = stats(xs)
report["rows"].append({"scenario": "rtx render accum=1", "pacing": "back-to-back", "transport": "keepalive", "client_ms": s})
print(f"  rtx accum=1  keepalive  client median {s['median']:6.2f}  mean {s['mean']:6.2f}  p95 {s['p95']:6.2f}  max {s['max']:7.2f} ms", flush=True)
for pause, n in ((0.25, 8), (1.0, 8), (6.0, 4)):                  # RTX after an idle gap: does a slower idle loop cost anything?
    xs = []
    for i in range(n):
        time.sleep(pause * random.uniform(0.8, 1.2))
        t = time.perf_counter()
        keep.call("render", view=VIEWS[i % 4], accum=1, name="bench_rtx")
        xs.append((time.perf_counter() - t) * 1000)
    s = stats(xs)
    report["rows"].append({"scenario": f"rtx render accum=1 after {pause} s idle", "pacing": "spaced", "transport": "keepalive", "client_ms": s})
    print(f"  rtx accum=1 after {pause:4.2f} s idle  client median {s['median']:6.2f}  mean {s['mean']:6.2f}  p95 {s['p95']:6.2f}  max {s['max']:7.2f} ms", flush=True)
if a.report:
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
