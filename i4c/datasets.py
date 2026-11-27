"""Dataset loaders. Every loader returns a Volume with arrays in (z, y, x) order."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Volume:
    name: str
    em: np.ndarray | None          # uint8 (z, y, x)
    seg: np.ndarray | None         # unsigned int (z, y, x), 0 = background
    voxel_nm_zyx: tuple[float, float, float]
    extras: dict = field(default_factory=dict)   # e.g. clefts, synapse annotations

    @property
    def size_um_xyz(self):
        a = self.em if self.em is not None else self.seg
        z, y, x = a.shape
        vz, vy, vx = self.voxel_nm_zyx
        return (x * vx / 1000.0, y * vy / 1000.0, z * vz / 1000.0)


def data_root() -> str:
    return os.environ.get("I4C_DATA") or ("/scratch/EM" if os.path.isdir("/scratch/EM") else os.path.expanduser("~/data/EM"))


def _h5(path, key):
    import h5py

    with h5py.File(path, "r") as f:
        return f[key][()]


def _normalize(em, norm_json):
    """Stretch EM to 0..255 using the stored min/max when present."""
    if os.path.isfile(norm_json):
        with open(norm_json) as f:
            n = json.load(f)
        lo, hi = float(n.get("min", 0)), float(n.get("max", 255))
        if hi > lo and (lo, hi) != (0.0, 255.0):
            em = np.clip((em.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return em


def load_snemi3d(name="AC4", root=None) -> Volume:
    """name: AC3 | AC4 | train (EM + labels), test (EM only). Kasthuri 2015, 30x6x6 nm."""
    d = os.path.join(root or data_root(), "SNEMI3D")
    em_p = os.path.join(d, f"{name}_em_inputs.h5")
    em = _normalize(_h5(em_p, "main"), em_p + ".norm.json")
    seg_p = os.path.join(d, f"{name}_labels.h5")
    seg = _h5(seg_p, "main") if os.path.isfile(seg_p) else None
    return Volume(f"snemi3d_{name}", em, seg, (30.0, 6.0, 6.0))


def load_cremi3d(name="A", root=None) -> Volume:
    """name: A | B | C. CREMI3D challenge (Drosophila), 40x4x4 nm, with clefts + synaptic partner annotations."""
    import h5py

    d = os.path.join(root or data_root(), "CREMI3D")
    p = os.path.join(d, f"sample_{name}_20160501.hdf")
    extras = {}
    with h5py.File(p, "r") as f:
        em = f["volumes/raw"][()]
        seg = f["volumes/labels/neuron_ids"][()]
        if "volumes/labels/clefts" in f:
            extras["clefts"] = f["volumes/labels/clefts"][()]
        if "annotations/ids" in f:
            a = f["annotations"]
            extras["annotations"] = {
                "ids": a["ids"][()],
                "locations_nm_zyx": a["locations"][()],
                "types": [t.decode() if isinstance(t, bytes) else str(t) for t in a["types"][()]],
                "partners_pre_post": a["presynaptic_site/partners"][()],
            }
    em = _normalize(em, os.path.join(d, f"cremi3d_sample_{name}_volume.h5.norm.json"))
    return Volume(f"cremi3d_{name}", em, seg, (40.0, 4.0, 4.0), extras)


MICRONS_BASE = "precomputed://https://storage.googleapis.com/iarpa_microns/minnie/minnie65/"


def load_microns(name="105000_80000_16500", root=None, size_nm=None, min_xy_nm=16.0) -> Volume:
    """MICrONS minnie65 cutout streamed from the public cloud bucket (no credentials needed).
    name: "<x>_<y>_<z>" centre in mip-0 segmentation voxels, optionally followed by the cutout size in
    micrometres, "<x>_<y>_<z>_<sx>x<sy>x<sz>um" (default 8.192 x 8.192 x 5.12 um). EM and segmentation are read
    at the first shared resolution with in-plane voxel size >= min_xy_nm."""
    from cloudvolume import CloudVolume

    parts = name.split("_")
    if size_nm is None:
        size_nm = (8192, 8192, 5120)
        if len(parts) > 3 and parts[3].endswith("um"):
            size_nm = tuple(float(v) * 1000.0 for v in parts[3][:-2].split("x"))
            if len(size_nm) != 3 or min(size_nm) <= 0:
                raise ValueError(f"cutout size must look like 16x16x10um, got {parts[3]!r}")

    def cv(sub, mip=0):
        return CloudVolume(MICRONS_BASE + sub, mip=mip, progress=False, fill_missing=True, use_https=True)

    seg0, seg_sub, errs = None, None, []
    for sub in ("seg_m1300", "seg_m943", "seg"):
        try:
            seg0, seg_sub = cv(sub), sub
            break
        except Exception as e:                                          # noqa: PERF203
            errs.append(f"{sub}: {type(e).__name__} {str(e)[:80]}")
    if seg0 is None:
        raise RuntimeError("no MICrONS segmentation layer reachable: " + "; ".join(errs))
    em0 = cv("em")

    def scales(v):
        return {tuple(float(x) for x in s["resolution"]): m for m, s in enumerate(v.info["scales"])}

    ss, se = scales(seg0), scales(em0)
    shared = sorted(r for r in ss if r in se and r[0] >= min_xy_nm)
    print(f"[i4c] microns seg={seg_sub} seg_res={sorted(ss)[:4]} em_res={sorted(se)[:4]} bounds_mip0={seg0.bounds}", flush=True)
    if not shared:
        raise RuntimeError(f"no shared resolution >= {min_xy_nm} nm between em {sorted(se)} and seg {sorted(ss)}")
    res = shared[0]
    r0 = np.array([float(x) for x in seg0.resolution])
    lo0, hi0 = np.array(seg0.bounds.minpt, float), np.array(seg0.bounds.maxpt, float)
    c = np.array([float(x) for x in parts[:3]])
    if not (np.all(c > lo0) and np.all(c < hi0)):
        print(f"[i4c] centre {c.tolist()} outside bounds, using volume centre", flush=True)
        c = (lo0 + hi0) / 2
    c_nm = c * r0
    start = np.round((c_nm - np.array(size_nm) / 2) / np.array(res)).astype(int)
    shape = np.round(np.array(size_nm) / np.array(res)).astype(int)
    end = start + shape
    sl = tuple(slice(int(a), int(b)) for a, b in zip(start, end))
    seg = np.asarray(cv(seg_sub, ss[res])[sl])[..., 0].transpose(2, 1, 0)
    em = np.asarray(cv("em", se[res])[sl])[..., 0].transpose(2, 1, 0)
    lo, hi = np.percentile(em[em > 0], (1, 99)) if (em > 0).any() else (0, 255)
    em = np.clip((em.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype(np.uint8)
    return Volume(f"microns_{name}", em, np.ascontiguousarray(seg), (res[2], res[1], res[0]),
                  {"source": MICRONS_BASE + seg_sub, "origin_vox": start.tolist(), "resolution_nm_xyz": list(res)})


LOADERS = {"snemi3d": load_snemi3d, "cremi3d": load_cremi3d, "microns": load_microns}


def load(dataset: str, name: str, root=None) -> Volume:
    return LOADERS[dataset](name, root)
