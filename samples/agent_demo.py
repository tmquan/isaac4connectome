"""Drive the render server the way an agent would, on the three sample datasets.
    python samples/agent_demo.py [--only snemi3d,cremi3d,microns]
Requires a running server (python -m i4c.server). Prints one timing line per step.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.client import Client  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="snemi3d,cremi3d,microns")
ap.add_argument("--report", default="")
a = ap.parse_args()
c = Client()
SAMPLES = {"snemi3d": ("snemi3d", "AC4", "on-prem"), "cremi3d": ("cremi3d", "A", "on-prem"),
           "microns": ("microns", "105000_80000_16500", "cloud")}
report = {}


def step(tag, label, cmd, **kw):
    t = time.time()
    try:
        r = c.call(cmd, **kw)
        ms = (time.time() - t) * 1000
        brief = {k: v for k, v in r.items() if k not in ("neurons", "partners", "pairs", "views", "png_base64")} if isinstance(r, dict) else r
        print(f"  {label:<26s} {ms:8.1f} ms  {json.dumps(brief)[:230]}", flush=True)
        report.setdefault(tag, {})[label] = {"ms": round(ms, 1), "result": brief}
        return r
    except Exception as e:
        print(f"  {label:<26s} FAILED  {str(e)[:900]}", flush=True)
        report.setdefault(tag, {})[label] = {"error": str(e)[:900]}
        return None


print("status", json.dumps(c.call("status"))[:300])
for key in a.only.split(","):
    ds, name, where = SAMPLES[key]
    print(f"\n=== {ds} {name} ({where}) ===", flush=True)
    info = step(key, "load_scene", "load_scene", dataset=ds, name=name, force=(key == "microns" and os.environ.get("I4C_FORCE") == "1"))
    if not info:
        continue
    top = step(key, "list_neurons", "list_neurons", limit=5)
    ids = [n["id"] for n in top["neurons"]] if top else []
    step(key, "render overview", "render", name=f"{key}_overview", accum=8)
    step(key, "render top", "render", name=f"{key}_top", view="top", accum=8)
    if ids:
        step(key, "neuron_info", "neuron_info", id=ids[0])
        con = step(key, "contacts", "contacts", id=ids[0], top=3)
        partners = [p["id"] for p in con["partners"]] if con else []
        step(key, "render neuron", "render", ids=[ids[0]], slices=False, name=f"{key}_neuron", accum=8)
        step(key, "render neuron+partners", "render", ids=[ids[0]] + partners, slices=False, name=f"{key}_partners", accum=8)
        step(key, "render 5 + slices", "render", ids=ids, slices=True, synapses=True, name=f"{key}_top5_slices", accum=8)
        z = info["shape_zyx"][0] // 4
        step(key, "set_slice z", "set_slice", axis="z", index=z)
        step(key, "render after slice", "render", ids=ids, view="iso2", name=f"{key}_slice_moved", accum=8)
        ctr = top["neurons"][0]["centroid_um"]
        step(key, "segment_at centroid", "segment_at", x_um=ctr[0], y_um=ctr[1], z_um=ctr[2])
    if ids:   # Warp volume renderer through the server
        step(key, "volume seg top5 (1st)", "render_volume", ids=ids, name=f"{key}_vol_seg5")
        step(key, "volume seg top5 jpg", "render_volume", ids=ids, name=f"{key}_vol_seg5")
        step(key, "volume seg top5 png", "render_volume", ids=ids, fmt="png", name=f"{key}_vol_seg5")
        step(key, "volume seg5+slices+syn", "render_volume", ids=ids, slices=True, synapses=True, name=f"{key}_vol_seg5_slices_syn")
        step(key, "volume all + slices", "render_volume", slices=True, view="iso2", name=f"{key}_vol_all_slices")
        for fmt in ("jpg", "png"):
            t = time.time()
            for i in range(20):
                c.call("render_volume", view=["iso", "iso2", "front", "side"][i % 4], fmt=fmt, name=f"{key}_loop")
            ms = (time.time() - t) / 20 * 1000
            print(f"  {'20 volume views ' + fmt:<26s} {ms:8.1f} ms each", flush=True)
            report[key][f"fast_volume_view_{fmt}_ms"] = round(ms, 1)
        t = time.time()                                          # image in the reply, nothing written to disk
        for i in range(20):
            c.call_image("render_volume", view=["iso", "iso2", "front", "side"][i % 4], save=False, name=f"{key}_loop")
        ms = (time.time() - t) / 20 * 1000
        print(f"  {'20 volume views inline':<26s} {ms:8.1f} ms each", flush=True)
        report[key]["fast_volume_view_inline_ms"] = round(ms, 1)
    syn = step(key, "synapses", "synapses", top=5)
    if syn and syn.get("available") and syn["pairs"]:
        p = syn["pairs"][0]
        pair = [p["pre"], p["post"]]
        step(key, "render synaptic pair", "render", ids=pair, slices=False, synapses=True, name=f"{key}_synapse_pair", accum=8)
        step(key, "volume synaptic pair", "render_volume", ids=pair, synapses=True, name=f"{key}_vol_synapse_pair")
    # agent loop: 20 fast single-frame views
    t = time.time()
    for i in range(20):
        c.call("render", view=["iso", "iso2", "front", "side"][i % 4], accum=1, name=f"{key}_loop")
    ms = (time.time() - t) / 20 * 1000
    print(f"  {'20 fast views':<26s} {ms:8.1f} ms each", flush=True)
    report[key]["fast_view_ms"] = round(ms, 1)

if a.report:
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
