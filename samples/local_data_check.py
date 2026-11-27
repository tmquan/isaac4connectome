"""The data a viewer keeps on its own computer (GET /data): parse every reply the way the page does, check it
against the scene, and report what travels (bytes before and after gzip) and how long the server takes.

    python samples/local_data_check.py <out dir>          (server on $I4C_URL, a scene with shapes loaded)
"""
import gzip
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

URL = os.environ.get("I4C_URL", "http://127.0.0.1:8765")
out_dir = sys.argv[1] if len(sys.argv) > 1 else "."


def call(cmd, **args):
    req = urllib.request.Request(URL + "/call", json.dumps({"cmd": cmd, "args": args}).encode(), {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    assert r["ok"], r
    return r["result"]


def data(cmd, version, **args):
    q = urllib.parse.urlencode({"cmd": cmd, "v": version, "args": json.dumps(args)})
    t = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request(URL + "/data?" + q, headers={"Accept-Encoding": "gzip"}), timeout=900)
    body = r.read()
    s = time.perf_counter() - t
    meta = json.loads(r.headers["X-I4C-Result"])["result"]
    sent = len(body)
    if r.headers.get("Content-Encoding") == "gzip":
        body = gzip.decompress(body)
    return body, meta, {"sent": sent, "raw": len(body), "s": s, "cache": r.headers.get("Cache-Control"), "type": r.headers.get("Content-Type")}


def unpack(body):
    n = int(np.frombuffer(body, np.uint32, 1)[0])
    head = json.loads(body[4:4 + n])
    return head, {a["name"]: np.frombuffer(body, a["dtype"], a["count"], 4 + n + a["offset"]) for a in head["arrays"]}


info = call("scene_info")
size = np.array(info["size_um_xyz"])
neurons = call("list_neurons", limit=100000)["neurons"]
top = [n["id"] for n in neurons]
print(f"[data] scene {info['scene']} version {info['version']} camera {info['camera']}; list_neurons carries bbox_um: {'bbox_um' in neurons[0]}")
rows, bad = [], 0
for label, ids in (("top 5", top[:5]), ("top 20", top[:20]), ("all", None)):
    body, meta, io = data("local_meshes", info["version"], ids=ids, budget_triangles=150000)
    head, arr = unpack(body)
    P = head["q_lo"] + arr["pos"].reshape(-1, 3).astype(np.float64) / 65535.0 * head["q_span"]
    T = arr["tri"].reshape(-1, 3)
    ok = len(P) == head["vertices"] and len(T) == head["triangles"] and T.max() < len(P)
    worst = 0.0
    for pid, v0, nv, t0, nt in head["parts"][:40]:                       # each part: inside its neuron's box, own vertices only
        lo, hi = (np.array(b) for b in call("neuron_info", id=int(pid))["bbox_um"])
        p, t = P[v0:v0 + nv], T[t0:t0 + nt]
        ok &= bool(t.min() >= v0 and t.max() < v0 + nv)
        worst = max(worst, float(np.maximum(lo - p.min(0), p.max(0) - hi).max()))
    body2, _, io2 = data("local_meshes", info["version"], ids=ids, budget_triangles=150000)
    bad += not ok
    rows.append({"what": "meshes " + label, **io, "server_ms": meta["ms"], "repeat_server_ms": _["ms"], "triangles": head["triangles"], "full_triangles": head["full_triangles"]})
    print(f"[data] meshes {label:6s}: {head['triangles']:8d} triangles (full {head['full_triangles']:9d}), {len(head['parts'])} parts, consistent {ok}, "
          f"farthest vertex outside its neuron's box {worst * 1000:.1f} nm; {io['raw'] / 1e6:.2f} MB raw, {io['sent'] / 1e6:.2f} MB sent; "
          f"server {meta['ms']:.0f} ms first, {_['ms']:.0f} ms again; {io['cache']}")
if info["shapes"].get("available"):
    for label, ids in (("top 5", top[:5]), ("top 20", top[:20]), ("all", None)):
        for kind in ("blobs", "skeleton"):
            body, meta, io = data("local_shapes", info["version"], ids=ids, kinds=[kind])
            head, arr = unpack(body)
            if kind == "blobs":
                b = arr["blobs"].reshape(-1, 13)
                want = sum(call("blobs", id=int(i), top=1)["blobs"] for i in head["ids"][:5])
                got = int((b[:, 12] < 5).sum())
                M = b[:, 3:12].reshape(-1, 3, 3).transpose(0, 2, 1).astype(np.float64)         # columns = semi-axes
                orth = float(np.abs(np.einsum("nij,nik->njk", M, M) * (1 - np.eye(3))).max() / np.einsum("nij,nij->n", M, M).max())
                inside = bool((b[:, :3] > -0.05 * size).all() and (b[:, :3] < 1.05 * size).all())
                ok = want == got and orth < 1e-4 and inside and np.isfinite(b).all()
                note = f"{len(b)} blobs; first five neurons {got} (blobs command: {want}); axes orthogonal to {orth:.1e}"
            else:
                a, e = arr["atoms"].reshape(-1, 5), arr["edges"].reshape(-1, 9)
                want = sum(call("skeleton", id=int(i))["atoms"] for i in head["ids"][:5])
                got = int((a[:, 4] < 5).sum())
                ok = want == got and np.isfinite(a).all() and np.isfinite(e).all() and bool((a[:, 3] > 0).all())
                note = f"{len(a)} points, {len(e)} links; first five neurons {got} points (skeleton command: {want})"
            bad += not ok
            rows.append({"what": f"{kind} {label}", **io, "server_ms": meta["ms"]})
            print(f"[data] {kind:8s} {label:6s}: {note}, consistent {ok}; {io['raw'] / 1e6:.2f} MB raw, {io['sent'] / 1e6:.2f} MB sent; server {meta['ms']:.0f} ms")
em = np.load(os.path.join(os.environ.get("I4C_CACHE", os.path.expanduser("~/data/i4c_cache")), info["scene"], "em.npy"), mmap_mode="r")
for ax, k in (("z", 0), ("y", 1), ("x", 2)):
    idx = info["slices_index"][ax]
    body, meta, io = data("local_slice", info["version"], axis=ax, index=idx, max_side=1024)
    import simplejpeg

    img = simplejpeg.decode_jpeg(body, colorspace="GRAY")[:, :, 0]
    ref = np.asarray(em[idx] if k == 0 else em[:, idx, :] if k == 1 else em[:, :, idx])
    st = [max(1, -(-n // 1024)) for n in ref.shape]
    ref = ref[::st[0], ::st[1]]
    err = float(np.abs(img.astype(int) - ref.astype(int)).mean()) if img.shape == ref.shape else float("nan")
    ok = img.shape == ref.shape and err < 6
    bad += not ok
    rows.append({"what": "slice " + ax, **io, "server_ms": None})
    print(f"[data] slice {ax} index {idx}: {img.shape[1]}x{img.shape[0]} px, mean abs difference to the EM section {err:.2f} grey levels, consistent {ok}; {io['sent'] / 1e3:.0f} kB; {io['type']}")
try:
    urllib.request.urlopen(URL + "/data?cmd=shutdown&args={}", timeout=30)
    print("[data] FAIL: /data accepted another command"); bad += 1
except urllib.error.HTTPError as e:
    print(f"[data] /data refuses other commands (HTTP {e.code})")
with open(os.path.join(out_dir, "local_data.json"), "w") as f:
    json.dump(rows, f, indent=1)
print(f"[data] {'OK' if not bad else 'FAILED: %d checks' % bad}")
sys.exit(1 if bad else 0)
