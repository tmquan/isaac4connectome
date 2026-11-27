"""RTX slice planes seen from both sides and after set_slice (needs a running server).
    python samples/slice_check.py <out dir> [tag]
Saves: planes from the front (iso) and from behind (iso2), then the z plane moved: first render, and one more
after a pause (a texture that is still loading shows up as a blurred plane in the first one).
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from i4c.client import Client  # noqa: E402

out, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
os.makedirs(out, exist_ok=True)
c = Client()
info = c.call("load_scene", dataset="cremi3d", name="A")
ids = [n["id"] for n in c.call("list_neurons", limit=5)["neurons"]]


def shot(name, **kw):
    t = time.perf_counter()
    data, r = c.call_image("render", ids=ids, slices=True, synapses=False, accum=8, save=False, **kw)
    with open(os.path.join(out, f"{tag}{name}.png"), "wb") as f:
        f.write(data)
    print(f"  {tag}{name:<28s} {(time.perf_counter() - t) * 1000:7.1f} ms", flush=True)


shot("1_front_iso", view="iso")
shot("2_behind_iso2", view="iso2")
shot("3_below", direction=[0.4, -0.6, -1.0])
t = time.perf_counter()
z = info["shape_zyx"][0] // 4
c.call("set_slice", axis="z", index=z)
print(f"  set_slice z={z}: {(time.perf_counter() - t) * 1000:.1f} ms", flush=True)
shot("4_moved_first_render", view="iso")
time.sleep(1.0)
shot("5_moved_second_render", view="iso")
c.call("set_slice", axis="x", index=info["shape_zyx"][2] // 4)
shot("6_x_moved_behind_iso2", view="iso2")
