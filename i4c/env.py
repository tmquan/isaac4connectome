"""Agent-facing command set over a Session: scene loading, neuron queries, renders, connectivity analytics.
Every command takes/returns plain JSON so it can be exposed over HTTP and MCP unchanged."""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import datasets
from .ingest import MESH_REGISTRATION, cache_root

try:                                                            # libjpeg-turbo without PIL's per-image overhead
    import simplejpeg
except ImportError:
    simplejpeg = None

VIEWS = {"iso": (1.0, -1.0, 0.7), "top": (0.0, 0.0, 1.0), "front": (0.0, -1.0, 0.0), "side": (1.0, 0.0, 0.0),
         "back": (0.0, 1.0, 0.0), "iso2": (-1.0, 0.6, 0.5)}


class Env:
    def __init__(self, session, out_dir):
        self.s = session
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.n_render = 0
        self.contacts = []
        self.synapses = []
        self._seg = None
        self._vol = None
        self._shapes = None                                       # skeletons + blobs of the scene (i4c.shapes.Shapes)
        self._syn_key = "all"
        self._lod = {}                                            # (id, triangle target) -> simplified mesh for a client
        self._em_mm = None
        self.n_data = 0                                           # replies with data for a client's local drawing
        self.idle_s = None                                        # set by the server (reported by status)

    @staticmethod
    def encode(img, fmt="jpg", quality=90):
        """-> (bytes, format). jpg encodes several times faster than png; raw is the RGB bytes, row by row."""
        if fmt == "raw":
            return np.ascontiguousarray(img).tobytes(), "raw"
        if fmt in ("jpg", "jpeg"):
            if simplejpeg is not None:
                return simplejpeg.encode_jpeg(np.ascontiguousarray(img), quality=int(quality), colorspace="RGB",
                                              colorsubsampling="420"), "jpg"
            from PIL import Image

            b = io.BytesIO()
            Image.fromarray(img).save(b, "JPEG", quality=int(quality))
            return b.getvalue(), "jpg"
        from PIL import Image

        b = io.BytesIO()
        Image.fromarray(img).save(b, "PNG", compress_level=1)
        return b.getvalue(), "png"

    def _nvjpeg(self, frame, quality):
        """JPEG on the GPU (nvJPEG through torchvision). frame: numpy (H, W, 3) or a Warp array (H, W) of vec3ub.
        A fraction of a millisecond on a free GPU, slower than the CPU encoder when the GPU is shared."""
        import torch
        import torchvision.io as tio

        x = torch.from_numpy(np.ascontiguousarray(frame)).cuda() if isinstance(frame, np.ndarray) else self._vol.wp.to_torch(frame)
        return tio.encode_jpeg(x.permute(2, 0, 1).contiguous(), quality=int(quality)).cpu().numpy().tobytes()

    def _emit(self, img, name, fmt, save=True, quality=90, b64=False):
        """Encode a frame and (optionally) save it. -> reply fields; '_image' carries the bytes for an inline reply.
        fmt: jpg | png | raw | nvjpg (JPEG encoded on the GPU; falls back to jpg when torchvision cannot do it)."""
        t = time.perf_counter()
        encoder = None
        if fmt == "nvjpg":
            try:
                data, fmt, encoder = self._nvjpeg(img, quality), "jpg", "nvjpeg"
            except Exception as e:                                # no torch / torchvision / CUDA encoder
                fmt, encoder = "jpg", f"cpu (nvjpeg unavailable: {type(e).__name__})"
        if not isinstance(img, np.ndarray) and encoder != "nvjpeg":
            img = img.numpy()                                     # frame still on the GPU: read it back
        if encoder != "nvjpeg":
            data, fmt = self.encode(img, fmt, quality)
        t1 = time.perf_counter()
        self.n_render += 1
        path = None
        if save:
            path = os.path.join(self.out, f"{self.n_render:04d}_{name}.{fmt}")
            with open(path, "wb") as f:
                f.write(data)
        mime = {"png": "image/png", "jpg": "image/jpeg"}.get(fmt, "application/octet-stream")
        out = {"path": path, "format": fmt, "bytes": len(data), "encode_ms": round((t1 - t) * 1000, 2),
               "write_ms": round((time.perf_counter() - t1) * 1000, 2), "_image": (data, mime)}
        if encoder:
            out["encoder"] = encoder
        if b64:
            out["png_base64"] = base64.b64encode(data).decode()
        return out

    def _synapse_subset(self, ids):
        """Synapses touching the selected neurons (all when ids is empty)."""
        if not ids:
            return self.synapses
        keep = set(ids)
        return [x for x in self.synapses if x["pre"] in keep or x["post"] in keep]

    def call(self, cmd, args=None):
        fn = getattr(self, "cmd_" + cmd, None)
        if fn is None:
            raise ValueError(f"unknown command {cmd!r}; available: {self.commands()}")
        return fn(**(args or {}))

    def commands(self):
        return sorted(k[4:] for k in dir(self) if k.startswith("cmd_"))

    def _need_scene(self):
        if self.s.meta is None:
            raise RuntimeError("no scene loaded: call load_scene first")

    # ------------------------------------------------------------------ scenes
    def cmd_status(self):
        m = self.s.meta
        return {"scene": m["scene"] if m else None, "commands": self.commands(), "resolution": [self.s.width, self.s.height],
                "boot_s": self.s.boot_s, "renders": self.n_render, "data_replies": self.n_data, "api": 2, "idle_s": self.idle_s,
                "encoder": "simplejpeg" if simplejpeg is not None else "PIL"}

    def cmd_list_scenes(self):
        cached = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(cache_root(), "*", "meta.json")))
        return {"cached": cached, "datasets": {
            "snemi3d": "on-prem; name = AC3 | AC4 | train",
            "cremi3d": "on-prem; name = A | B | C (has synapse annotations)",
            "microns": "cloud; name = '<x>_<y>_<z>' centre in mip-0 voxels, e.g. 105000_80000_16500; add '_<sx>x<sy>x<sz>um' "
                       "for another cutout size, e.g. 105000_80000_16500_16x16x10um (default 8.192x8.192x5.12 um)"}}

    def cmd_load_scene(self, dataset, name, force=False, max_neurons=0, min_voxels=500, down_xy=0, reduction=4):
        """Open a scene, ingesting it first (meshing + USD) if it is not cached. Mesh detail, used only when the
        scene is ingested: down_xy = in-plane label downsampling before meshing (0 = auto), reduction = mesh
        simplification factor. Meshing is over 90 % of the ingest time of a large cutout."""
        t = time.time()
        scene_dir = os.path.join(cache_root(), f"{dataset}_{name}")
        ingest_s = 0.0
        stale = False
        if os.path.isfile(os.path.join(scene_dir, "meta.json")):
            with open(os.path.join(scene_dir, "meta.json")) as f:     # scenes meshed before the registration fix
                stale = json.load(f).get("mesh_registration", 1) < MESH_REGISTRATION
        if force or stale or not os.path.isfile(os.path.join(scene_dir, "meta.json")):
            cmd = [sys.executable, "-m", "i4c.ingest", dataset, str(name), "--min-voxels", str(min_voxels),
                   "--max-neurons", str(max_neurons), "--down-xy", str(int(down_xy)), "--reduction", str(int(reduction)),
                   "--out", scene_dir]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            if r.returncode != 0:
                raise RuntimeError("ingest failed: " + (r.stderr or r.stdout)[-1500:])
            ingest_s = round(time.time() - t, 2)
        open_s = self.s.open(scene_dir)
        self._seg = None
        self._vol = None
        self._shapes = None
        self._syn_key = "all"
        self.contacts, self.synapses = [], []
        for attr, fn in (("contacts", "contacts.json"), ("synapses", "synapses.json")):
            p = os.path.join(scene_dir, fn)
            if os.path.isfile(p):
                with open(p) as f:
                    setattr(self, attr, json.load(f))
        return dict(self.cmd_scene_info(), ingest_s=ingest_s, open_s=open_s, reingested_for_mesh_registration=bool(stale and not force))

    def cmd_scene_info(self):
        self._need_scene()
        m = self.s.meta
        return {k: m[k] for k in ("scene", "unit", "shape_zyx", "voxel_nm_zyx", "size_um_xyz", "n_neurons", "n_faces", "slices_index")} | {
            "n_contacts": len(self.contacts), "n_synapses": len(self.synapses), "views": sorted(VIEWS),
            "shapes": self._get_shapes().summary() if self._get_shapes() else {"available": False},
            "camera": {"focal": self.s._focal, "haperture": self.s._hap, "width": self.s.width, "height": self.s.height},
            "version": self._version()}

    def _version(self):
        """Changes when the scene cache or its shapes file is rebuilt: the key of a client's local cache."""
        t = [int(os.path.getmtime(p)) if os.path.exists(p) else 0
             for p in (os.path.join(self.s.scene_dir, f) for f in ("meta.json", "shapes.npz"))]
        return f"{self.s.meta['scene']}-{t[0]}-{t[1]}"

    # ------------------------------------------------------- skeletons and blobs
    def _get_shapes(self):
        if self._shapes is None:
            from . import shapes

            self._shapes = shapes.load(self.s.scene_dir)
        return self._shapes

    def _need_shapes(self):
        self._need_scene()
        sh = self._get_shapes()
        if sh is None:
            raise ValueError("this scene has no skeletons and blobs yet: call build_shapes first (it can take minutes)")
        return sh

    def cmd_build_shapes(self, const_nm=300.0, beta=2.0, force=False, blob_const_nm=100.0):
        """Compute the medial skeleton and the Gaussian blobs of every neuron of the scene and cache them
        (shapes.npz in the scene folder). const_nm: TEASAR pruning constant of the skeleton; blob_const_nm: that of
        the finer skeleton the blobs are cut along; beta: spacing of medial atoms and of blobs along their skeleton
        in units of the local radius. Returns at once if they exist with these values."""
        self._need_scene()
        t = time.time()
        sh = self._get_shapes()
        if (sh is not None and not force and sh.params["const_nm"] == float(const_nm) and sh.params["beta"] == float(beta)
                and sh.params["blob_const_nm"] == float(blob_const_nm)):
            return dict(sh.summary(), built=False)
        cmd = [sys.executable, "-m", "i4c.shapes", self.s.scene_dir, "--const-nm", str(float(const_nm)), "--beta", str(float(beta)),
               "--blob-const-nm", str(float(blob_const_nm))]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if r.returncode != 0:
            raise RuntimeError("build_shapes failed: " + (r.stderr or r.stdout)[-1500:])
        self._shapes = None
        if self._vol is not None:
            self._vol._shape.clear()
        return dict(self._need_shapes().summary(), built=True, build_s=round(time.time() - t, 1))

    def cmd_skeleton(self, id):
        """Medial skeleton of a neuron: node, branch and end point counts, radius, lengths, and a point that is
        guaranteed to lie inside the neuron (centre of its largest inscribed ball)."""
        return self._need_shapes().skeleton_summary(int(id))

    def cmd_blobs(self, id, top=5):
        """Gaussian blobs of a neuron: count, shape classes (needle / sheet / ball) and the `top` largest blobs.
        The blobs' total volume and centroid equal the neuron's."""
        return self._need_shapes().blob_summary(int(id), int(top))

    # ----------------------------------------------------------------- neurons
    def cmd_list_neurons(self, limit=20, offset=0, sort="volume"):
        self._need_scene()
        ns = self.s.meta["neurons"]
        if sort == "id":
            ns = sorted(ns, key=lambda n: n["id"])
        rows = [{"id": n["id"], "volume_um3": n["volume_um3"], "centroid_um": n["centroid_um"], "bbox_um": n["bbox_um"]}
                for n in ns[offset:offset + limit]]
        return {"total": len(self.s.meta["neurons"]), "neurons": rows}

    def cmd_neuron_info(self, id):
        self._need_scene()
        n = dict(self.s._by_id[int(id)])
        lo, hi = np.array(n["bbox_um"])
        n["extent_um"] = [round(float(x), 4) for x in hi - lo]
        n["n_contacts"] = sum(1 for a, b, _ in self.contacts if int(id) in (a, b))
        n["synapses_out"] = sum(1 for x in self.synapses if x["pre"] == int(id))
        n["synapses_in"] = sum(1 for x in self.synapses if x["post"] == int(id))
        return n

    def cmd_segment_at(self, x_um, y_um, z_um):
        """Segment id at a point (scene coordinates, micrometres)."""
        self._need_scene()
        if self._seg is None:
            self._seg = np.load(os.path.join(self.s.scene_dir, "seg.npy"), mmap_mode="r")
        vz, vy, vx = self.s.meta["voxel_nm_zyx"]
        Z, Y, X = self._seg.shape
        z, y, x = int(z_um * 1000 // vz), int(y_um * 1000 // vy), int(x_um * 1000 // vx)
        if not (0 <= z < Z and 0 <= y < Y and 0 <= x < X):
            return {"id": None, "inside": False}
        return {"id": int(self._seg[z, y, x]), "inside": True, "voxel_zyx": [z, y, x]}

    # ------------------------------------------------------------ connectivity
    def cmd_contacts(self, id, top=10):
        """Neurons physically touching `id`, ranked by shared membrane area."""
        self._need_scene()
        i = int(id)
        rows = [{"id": b if a == i else a, "area_um2": ar} for a, b, ar in self.contacts if i in (a, b)]
        return {"id": i, "n_partners": len(rows), "partners": rows[:top]}

    def cmd_synapses(self, id=None, top=20):
        """Annotated synapses (CREMI3D). With id: partners grouped by direction; without: strongest pre->post pairs."""
        self._need_scene()
        if not self.synapses:
            return {"available": False, "note": "this scene has no synapse annotations; use contacts instead"}
        cnt = {}
        for x in self.synapses:
            if id is None or int(id) in (x["pre"], x["post"]):
                cnt[(x["pre"], x["post"])] = cnt.get((x["pre"], x["post"]), 0) + 1
        pairs = sorted(cnt.items(), key=lambda kv: -kv[1])
        out = {"available": True, "n_synapses": sum(cnt.values()),
               "pairs": [{"pre": a, "post": b, "count": c} for (a, b), c in pairs[:top]]}
        if id is not None:
            out["id"] = int(id)
            out["outputs"] = sum(c for (a, _), c in cnt.items() if a == int(id))
            out["inputs"] = sum(c for (_, b), c in cnt.items() if b == int(id))
        return out

    # ------------------------------------------------------------------ render
    def cmd_set_slice(self, axis, index):
        self._need_scene()
        return {"axis": axis, "index": self.s.set_slice(axis, int(index))}

    def cmd_render(self, ids=None, view="iso", direction=None, frame="auto", slices=None, synapses=None,
                   accum=4, name="view", b64=False, fmt="png", save=True, quality=90, zoom=1.0, scale=1.0):
        """Render an image (PNG by default). ids: show only these neurons (None = all). view: named view or pass
        direction=[x,y,z]. frame: 'auto' (selected neurons if ids else scene) | 'scene'. accum: frames averaged
        (1 = fastest). save=False: do not write a file (for inline replies). zoom: 1 = the framed box fills the
        image, 2 = camera at half that distance. scale: 0.5 returns the image at half width and height (fewer
        bytes for a slow link; the frame is still rendered at full size)."""
        self._need_scene()
        t = time.time()
        s = self.s
        if ids:
            ids = [int(i) for i in ids if int(i) in s._by_id]
            s.show_only(ids)
        else:
            s.show_all()
        if slices is not None:
            s.set_slices_visible(bool(slices))
        if synapses is not None:
            s.set_synapses_visible(bool(synapses))
            if synapses and self.synapses:                      # only the synapses of the selected neurons
                key = tuple(sorted(ids)) if ids else "all"
                if key != self._syn_key:
                    sub = self._synapse_subset(ids)
                    s.set_synapse_points([x["pre_um"] for x in sub], [x["post_um"] for x in sub])
                    self._syn_key = key
        d = tuple(direction) if direction else VIEWS.get(view, VIEWS["iso"])
        margin = 1.0 / min(max(float(zoom), 0.05), 50.0)
        if ids and frame == "auto":
            bb = np.array([s._by_id[i]["bbox_um"] for i in ids])
            s.frame_box(bb[:, 0].min(0), bb[:, 1].max(0), d, margin)
        else:
            s.frame_box((0, 0, 0), s.meta["size_um_xyz"], d, margin)
        img = s.capture(accum=int(accum))
        k = int(round(1.0 / min(max(float(scale), 0.125), 1.0)))
        if k > 1:                                                 # box filter by an integer factor
            h, w = img.shape[0] // k * k, img.shape[1] // k * k
            img = img[:h, :w, :3].reshape(h // k, k, w // k, k, 3).mean((1, 3)).astype(np.uint8)
        out = self._emit(img, name, fmt, save, quality, b64)
        out.update(ms=round((time.time() - t) * 1000, 1), width=img.shape[1], height=img.shape[0], shown=len(ids) if ids else s.meta["n_neurons"])
        return out

    def cmd_render_volume(self, mode="seg", ids=None, view="iso", direction=None, frame="auto", slices=False,
                          synapses=False, steps=400, sigma=None, lo=0.35, hi=0.75, name="volume", b64=False, fmt="jpg",
                          save=True, quality=90, zoom=1.0, rep="voxel", skeleton_radius="medial", blob_scale=None, scale=1.0):
        """Fast direct volume rendering (Warp ray marching on the GPU), same camera as render.
        mode 'seg': segments in their colours, textured by EM; ids isolates neurons. mode 'em': raw EM membranes.
        slices: draw the EM slice planes (positions from set_slice). synapses: draw synapse markers, limited to
        the selected neurons when ids is given. steps: samples along the scene diagonal. sigma: opacity per um.
        fmt: jpg | png | raw (RGB bytes, no encoding: for a client on the same machine) | nvjpg (JPEG encoded on the
        GPU: fastest on a free GPU, slow on a shared one). save=False: do not write a file (for inline replies).
        zoom: as in render. Does not move the RTX camera.
        rep: 'voxel' (default, the modes above) | 'skeleton' | 'blobs' | 'skeleton+blobs': draw the neurons' medial
        skeleton (tubes) or Gaussian blobs (ellipsoids d^2 <= 5) instead of their voxels; needs build_shapes.
        skeleton_radius: 'medial' (inscribed radius), 'thin', or a radius in um. blob_scale: Mahalanobis radius of
        the ellipsoids (default sqrt 5). scale: 0.5 renders at half width and height (same framing; fewer bytes
        and less work, for a slow link)."""
        self._need_scene()
        t = time.time()
        s = self.s
        first = self._vol is None
        if first:
            from .volren import VolumeRenderer

            self._vol = VolumeRenderer(s.scene_dir, s.meta)
        if ids:
            ids = [int(i) for i in ids if int(i) in s._by_id]
        d = tuple(direction) if direction else VIEWS.get(view, VIEWS["iso"])
        margin = 1.0 / min(max(float(zoom), 0.05), 50.0)
        sc = min(max(float(scale), 0.125), 1.0)
        W, H = max(16, int(round(s.width * sc))), max(16, int(round(s.height * sc)))
        if ids and frame == "auto":
            bb = np.array([s._by_id[i]["bbox_um"] for i in ids])
            eye, target = s.box_camera(bb[:, 0].min(0), bb[:, 1].max(0), d, margin)
        else:
            eye, target = s.box_camera((0, 0, 0), s.meta["size_um_xyz"], d, margin)
        markers = None
        if synapses and self.synapses:
            sub = self._synapse_subset(ids)
            markers = [(x["pre_um"], (1.0, 0.1, 0.1)) for x in sub] + [(x["post_um"], (0.1, 0.9, 1.0)) for x in sub]
        t1 = time.perf_counter()
        planes = dict(s.meta["slices_index"]) if slices else None
        if rep != "voxel":
            kinds = tuple(sorted(set(str(rep).split("+")) & {"skeleton", "blobs"}))
            if not kinds or len(kinds) != len(str(rep).split("+")):
                raise ValueError("rep must be voxel, skeleton, blobs or skeleton+blobs")
            sh = self._need_shapes()
            radius = skeleton_radius
            if radius == "thin":
                radius = 0.004 * float(np.linalg.norm(s.meta["size_um_xyz"]))
            key = (kinds, tuple(ids) if ids else None, str(radius), blob_scale)
            shape = self._vol.shape_mesh(key, lambda: sh.geometry(ids or None, kinds, radius, blob_scale))
            img = self._vol.cast(eye, target, W, H, shape, focal=s._focal, haperture=s._hap, slices=planes, markers=markers)
            if fmt != "nvjpg":
                img = img.numpy()
        else:
            kw = dict(mode=mode, ids=ids or None, focal=s._focal, haperture=s._hap, steps=int(steps), lo=lo, hi=hi, sigma=sigma,
                      slices=planes, markers=markers)
            if fmt == "nvjpg":                                    # the frame stays on the GPU for the encoder
                img = self._vol.march(eye, target, W, H, **kw)
            else:
                img = self._vol.render(eye, target, W, H, **kw)
        render_ms = round((time.perf_counter() - t1) * 1000, 2)
        out = self._emit(img, name, fmt, save, quality, b64)
        out.update(ms=round((time.time() - t) * 1000, 2), render_ms=render_ms, width=W, height=H, mode=mode, rep=rep,
                   markers=len(markers) if markers else 0, first_call_load_s=self._vol.load_s if first else 0.0, **self._vol.last)
        return out

    # ------------------------------------------- data for a client that draws the scene itself (the viewer)
    def _pack(self, header, *arrays):
        """One self-describing binary reply: uint32 length of the JSON header, the header (padded to 4 bytes), then
        the arrays back to back (each padded to 4 bytes). The header lists each array's dtype, offset and length."""
        blobs, off, table = [], 0, []
        for name, a in arrays:
            b = np.ascontiguousarray(a).tobytes()
            b += b"\0" * (-len(b) % 4)
            table.append({"name": name, "dtype": str(a.dtype), "offset": off, "count": int(a.size)})
            blobs.append(b)
            off += len(b)
        h = json.dumps(header | {"arrays": table}, separators=(",", ":")).encode()
        h += b" " * (-len(h) % 4)
        data = np.uint32(len(h)).tobytes() + h + b"".join(blobs)
        self.n_data += 1
        return {"bytes": len(data), "_image": (data, "application/octet-stream")}

    def _mesh(self, nid):
        from pxr import UsdGeom

        m = UsdGeom.Mesh(self.s.stage.GetPrimAtPath(self.s._by_id[nid]["prim"]))
        return (np.asarray(m.GetPointsAttr().Get(), np.float64).reshape(-1, 3),
                np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int64).reshape(-1, 3))

    def _lod_mesh(self, nid, target):
        """A neuron's mesh simplified to about `target` triangles by vertex clustering (vertices in one grid cell
        merge to their mean). Crude but fast: a stand-in drawn by the client while the view moves."""
        key = (nid, int(target))
        if key not in self._lod:
            V, F = self._mesh(nid)
            if len(F) > target:
                a, b = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
                cell = float(np.sqrt(np.linalg.norm(np.cross(a, b), axis=1).sum() / target))      # ~2 triangles per cell
                for _ in range(4):
                    q = np.floor((V - V.min(0)) / cell).astype(np.int64)
                    n = q.max(0) + 1
                    _, inv = np.unique((q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2], return_inverse=True)
                    Fc = inv[F]
                    Fc = Fc[(Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])]
                    if len(Fc) <= 1.25 * target:
                        break
                    cell *= float(np.sqrt(len(Fc) / target))
                cnt = np.bincount(inv).astype(np.float64)
                V = np.stack([np.bincount(inv, V[:, k]) / cnt for k in range(3)], 1)
                F = Fc
            self._lod[key] = (V.astype(np.float32), F.astype(np.uint32))
        return self._lod[key]

    def cmd_local_meshes(self, ids=None, budget_triangles=300000):
        """Simplified meshes for a client that draws them itself (binary reply; see _pack). ids: None = all neurons.
        budget_triangles: total for the selection, shared in proportion to each neuron's full mesh (at least 300
        each). Positions are uint16 on a grid over the scene box grown by 2 % (q_lo, q_span, um)."""
        self._need_scene()
        t = time.time()
        s = self.s
        ids = [int(i) for i in ids if int(i) in s._by_id] if ids else [n["id"] for n in s.meta["neurons"]]
        if not ids:
            raise ValueError("no known neuron in ids")
        faces = np.array([s._by_id[i]["n_faces"] for i in ids], np.float64)
        share = np.maximum(300, float(budget_triangles) * faces / faces.sum()).astype(int)
        size = np.array(s.meta["size_um_xyz"], np.float64)
        lo, span = -0.02 * size, 1.04 * size
        P, T, parts, nv, nt = [], [], [], 0, 0
        for i, target in zip(ids, share):
            V, F = self._lod_mesh(i, int(target))
            parts.append([str(i), nv, len(V), nt, len(F)])
            P.append(V), T.append(F + np.uint32(nv))
            nv, nt = nv + len(V), nt + len(F)
        pos = np.clip((np.concatenate(P) - lo) / span * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        out = self._pack({"kind": "meshes", "q_lo": lo.tolist(), "q_span": span.tolist(), "vertices": nv, "triangles": nt,
                          "full_triangles": int(faces.sum()), "parts": parts, "parts_columns": ["id", "v0", "nv", "t0", "nt"]},
                         ("pos", pos), ("tri", np.concatenate(T).astype(np.uint32)))
        out.update(vertices=nv, triangles=nt, full_triangles=int(faces.sum()), neurons=len(ids), ms=round((time.time() - t) * 1000, 1))
        return out

    def cmd_local_shapes(self, ids=None, kinds=("skeleton", "blobs")):
        """Skeletons and / or blobs in parametric form for a client that draws them itself (binary reply; see _pack).
        blobs: 13 floats each = centre (3), the 3x3 matrix that maps the unit sphere onto the ellipsoid d^2 <= 5
        (column by column), owner. atoms: 5 = centre, radius, owner. edges: 9 = end a (xyz, r), end b (xyz, r), owner.
        owner indexes `ids` in the header. Needs build_shapes."""
        self._need_scene()
        from .shapes import K_ENV

        sh = self._need_shapes()
        t = time.time()
        if ids:
            ids = [int(i) for i in ids if int(i) in sh.index]
        else:
            ids = [int(i) for i in sh.ids]
        slot = {sh.index[i]: k for k, i in enumerate(ids)}                       # row of the shapes file -> owner
        arrays = []
        if "blobs" in kinds:
            ks, rows, own = sh._rows(ids, sh.blob_off)
            lam, R = np.linalg.eigh(sh.blob_cov[rows].astype(np.float64)) if len(rows) else (np.zeros((0, 3)), np.zeros((0, 3, 3)))
            M = R * (K_ENV * np.sqrt(np.maximum(lam, 0.0)))[:, None, :]            # columns = semi-axes
            b = np.zeros((len(rows), 13), np.float32)
            if len(rows):
                b[:, :3], b[:, 3:12], b[:, 12] = sh.blob_mu[rows], M.transpose(0, 2, 1).reshape(-1, 9), [slot[k] for k in own]
            arrays.append(("blobs", b))
        if "skeleton" in kinds:
            ks, rows, own = sh._rows(ids, sh.atom_off)
            a = np.zeros((len(rows), 5), np.float32)
            if len(rows):
                a[:, :3], a[:, 3], a[:, 4] = sh.atom_xyz[rows], sh.atom_r[rows], [slot[k] for k in own]
            e = np.concatenate([sh.atom_edges[sh.atom_edge_off[k]:sh.atom_edge_off[k + 1]] for k in ks]) if ks else np.zeros((0, 2), np.int64)
            g = np.zeros((len(e), 9), np.float32)
            if len(e):
                g[:, 0:3], g[:, 3], g[:, 4:7], g[:, 7] = sh.atom_xyz[e[:, 0]], sh.atom_r[e[:, 0]], sh.atom_xyz[e[:, 1]], sh.atom_r[e[:, 1]]
                g[:, 8] = [slot[k] for k in np.searchsorted(sh.atom_off, e[:, 0], side="right") - 1]
            arrays += [("atoms", a), ("edges", g)]
        counts = {n: int(len(a)) for n, a in arrays}
        out = self._pack({"kind": "shapes", "ids": [str(i) for i in ids], "counts": counts,
                          "thin_radius_um": 0.004 * float(np.linalg.norm(self.s.meta["size_um_xyz"]))}, *arrays)
        out.update(neurons=len(ids), ms=round((time.time() - t) * 1000, 1), **counts)
        return out

    def cmd_local_slice(self, axis, index=None, max_side=1024, quality=80):
        """One EM section as a JPEG for a client that draws the slice planes itself. axis x | y | z; index: voxel
        index (default: where the scene's plane is). Rows run along y for a z section and along z otherwise;
        columns along x (z and y sections) or y (x section). Sides longer than max_side are subsampled."""
        self._need_scene()
        if self._em_mm is None:
            self._em_mm = np.load(os.path.join(self.s.scene_dir, "em.npy"), mmap_mode="r")
        em, ax = self._em_mm, {"z": 0, "y": 1, "x": 2}[axis]
        k = int(self.s.meta["slices_index"][axis] if index is None else index)
        k = min(max(k, 0), em.shape[ax] - 1)
        img = np.asarray(em[k] if ax == 0 else em[:, k, :] if ax == 1 else em[:, :, k])
        st = [max(1, -(-n // int(max_side))) for n in img.shape]
        img = np.ascontiguousarray(img[::st[0], ::st[1]])
        data, fmt = self.encode(np.repeat(img[:, :, None], 3, 2), "jpg", quality)
        self.n_data += 1
        return {"axis": axis, "index": k, "width": img.shape[1], "height": img.shape[0], "bytes": len(data), "_image": (data, "image/jpeg")}

    def cmd_client_stats(self, **stats):
        """A viewer reports what it measured on its side (frames per second, round trip, bytes): one JSON line per
        call in client_stats.txt of the server's output folder."""
        with open(os.path.join(self.out, "client_stats.txt"), "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2)} | stats) + "\n")
        return {}
