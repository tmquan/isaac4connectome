"""Isaac Sim session for connectomics scenes: boot, open a scene cache, drive the camera, capture frames fast.

Findings baked in (GB300 / aarch64, Isaac Sim 6.2.0):
  * DLSS ray reconstruction cannot initialise -> real-time RTX needs the DL denoiser switched off at startup.
  * Annotator data only refreshes every frame while the timeline plays with capture-on-play; then a camera move
    reaches the image in one app.update() (~60 ms) instead of ~450 ms through rep.orchestrator.step().
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

KIT_FLAGS = [
    "--/rtx-transient/dldenoiser/enabled=false",
    "--/rtx/newDenoiser/enabled=false",
    "--/rtx/post/dlssrr/enabled=false",
    # measured: ~20% faster frames, no visible change for flat-coloured neuron meshes
    "--/rtx/rtpt/cached/enabled=false",
    "--/rtx/rtpt/lightcache/cached/enabled=false",
    # measured: capture delay 5 -> 4 frames
    "--/app/updateOrder/checkForHydraRenderComplete=1000",
    # with texture streaming on, the first render after set_slice shows the new EM texture still blurred
    # (jobs/19_slices.sh: sharpness of the moved plane 21 streaming vs 41 without; 44-48 once fully loaded)
    "--/rtx-transient/resourcemanager/enableTextureStreaming=false",
]


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Row-major camera-to-world matrix (USD cameras look down -Z, +Y up)."""
    e, t, u = (np.asarray(a, dtype=np.float64) for a in (eye, target, up))
    f = t - e
    f /= np.linalg.norm(f)
    if abs(float(np.dot(f, u))) > 0.999:                      # looking straight along 'up'
        u = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    v = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = r, v, -f, e
    return m


class Session:
    CAM = "/World/I4C_Cam"

    def __init__(self, width=1280, height=720, renderer="RaytracedLighting", kit_flags=None):
        t = time.time()
        # I4C_KIT_FLAGS: extra Kit settings for experiments, e.g. "--/rtx-transient/resourcemanager/enableTextureStreaming=false"
        sys.argv = sys.argv[:1] + list(KIT_FLAGS if kit_flags is None else kit_flags) + os.environ.get("I4C_KIT_FLAGS", "").split()
        from isaacsim import SimulationApp

        self.app = SimulationApp({"headless": True, "width": width, "height": height, "anti_aliasing": 0, "renderer": renderer})
        self.width, self.height = width, height
        self.boot_s = round(time.time() - t, 2)
        self.meta = None
        self.stage = None
        self._ann = None
        self._rp = None
        self._hidden = set()

    # ------------------------------------------------------------------ scene
    def open(self, scene_dir):
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from pxr import Gf, UsdGeom

        t = time.time()
        with open(os.path.join(scene_dir, "meta.json")) as f:
            self.meta = json.load(f)
        self._by_id = {n["id"]: n for n in self.meta["neurons"]}
        self.scene_dir = scene_dir
        self._em = None
        ctx = omni.usd.get_context()
        ctx.open_stage(os.path.join(scene_dir, "scene.usdc"))
        for _ in range(600):
            self.app.update()
            _, _, loading = ctx.get_stage_loading_status()
            if loading == 0 and ctx.get_stage() is not None:
                break
        self.stage = ctx.get_stage()
        self._two_sided_slices()
        cam = UsdGeom.Camera.Define(self.stage, self.CAM)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 100000.0))
        self._cam_xf = cam.AddTransformOp()
        self._focal = float(cam.GetFocalLengthAttr().Get())
        self._hap = float(cam.GetHorizontalApertureAttr().Get())
        self._rp = rep.create.render_product(self.CAM, (self.width, self.height))
        self._ann = rep.AnnotatorRegistry.get_annotator("rgb")
        self._ann.attach([self._rp])
        rep.orchestrator.set_capture_on_play(True)
        omni.timeline.get_timeline_interface().play()
        self.frame_scene()
        for _ in range(20):                                    # warm up: shaders, BVH, textures
            self.app.update()
        self._hidden = set()
        return round(time.time() - t, 2)

    # ----------------------------------------------------------------- camera
    def set_camera(self, eye, target, up=(0.0, 0.0, 1.0)):
        from pxr import Gf

        self._cam_xf.Set(Gf.Matrix4d(*look_at(eye, target, up).reshape(-1).tolist()))
        self._eye, self._target = list(map(float, eye)), list(map(float, target))

    def box_camera(self, lo, hi, direction=(1.0, -1.0, 0.7), margin=1.0):
        """Eye and target that frame a box from a direction. Pure: does not touch the stage, so a fast view
        leaves the RTX scene unchanged."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = (lo + hi) / 2
        radius = float(np.linalg.norm(hi - lo)) / 2
        hfov = 2 * math.atan(self._hap / (2 * self._focal))
        vfov = 2 * math.atan(math.tan(hfov / 2) * self.height / self.width)
        dist = margin * radius / math.sin(min(hfov, vfov) / 2)
        d = np.asarray(direction, float)
        d /= np.linalg.norm(d)
        return (c + d * dist).tolist(), c.tolist()

    def frame_box(self, lo, hi, direction=(1.0, -1.0, 0.7), margin=1.0):
        eye, target = self.box_camera(lo, hi, direction, margin)
        self.set_camera(eye, target)

    def camera(self):
        """Current camera as plain numbers (shared with the Warp volume renderer)."""
        return {"eye": self._eye, "target": self._target, "focal": self._focal, "haperture": self._hap}

    def frame_scene(self, direction=(1.0, -1.0, 0.7)):
        self.frame_box((0, 0, 0), self.meta["size_um_xyz"], direction)

    def frame_neuron(self, nid, direction=(1.0, -1.0, 0.7)):
        lo, hi = self._by_id[int(nid)]["bbox_um"]
        self.frame_box(lo, hi, direction)

    # ------------------------------------------------------------- visibility
    def _set_visible(self, path, visible):
        from pxr import UsdGeom

        prim = self.stage.GetPrimAtPath(path)
        if prim:
            img = UsdGeom.Imageable(prim)
            img.MakeVisible() if visible else img.MakeInvisible()

    def show_only(self, ids):
        keep = {int(i) for i in ids}
        for n in self.meta["neurons"]:
            want_hidden = n["id"] not in keep
            if want_hidden != (n["id"] in self._hidden):
                self._set_visible(n["prim"], not want_hidden)
                (self._hidden.add if want_hidden else self._hidden.discard)(n["id"])

    def show_all(self):
        for i in list(self._hidden):
            self._set_visible(self._by_id[i]["prim"], True)
        self._hidden.clear()

    def set_slices_visible(self, visible=True):
        self._set_visible("/World/Slices", visible)

    def set_synapses_visible(self, visible=True):
        self._set_visible("/World/Synapses", visible)

    def set_synapse_points(self, pre_pts, post_pts, width=0.12):
        """Replace the synapse markers (red = presynaptic, cyan = postsynaptic) with the given points (um)."""
        from pxr import Gf, UsdGeom

        prim = self.stage.GetPrimAtPath("/World/Synapses")
        if not prim:
            return False
        sp = UsdGeom.Points(prim)
        pts = list(pre_pts) + list(post_pts)
        sp.GetPointsAttr().Set([Gf.Vec3f(*p) for p in pts])
        sp.GetWidthsAttr().Set([width] * len(pts))
        sp.GetDisplayColorPrimvar().Set([Gf.Vec3f(1.0, 0.1, 0.1)] * len(pre_pts) + [Gf.Vec3f(0.1, 0.9, 1.0)] * len(post_pts))
        return True

    def _two_sided_slices(self):
        """Scenes ingested before the planes had two faces: rebuild each plane with a face towards either side."""
        from pxr import Gf, Sdf, UsdGeom

        from .ingest import SLICE_COUNTS, SLICE_INDICES, SLICE_ST, slice_points

        for k, axis in enumerate("xyz"):
            prim = self.stage.GetPrimAtPath(f"/World/Slices/{axis}")
            if not prim:
                continue
            m = UsdGeom.Mesh(prim)
            pts = m.GetPointsAttr().Get()
            if pts is None or len(pts) != 4:
                continue
            m.GetPointsAttr().Set([Gf.Vec3f(*p) for p in slice_points(axis, float(pts[0][k]), self.meta["size_um_xyz"])])
            m.GetFaceVertexCountsAttr().Set(SLICE_COUNTS)
            m.GetFaceVertexIndicesAttr().Set(SLICE_INDICES)
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                [Gf.Vec2f(*uv) for uv in SLICE_ST])

    def set_slice(self, axis, index):
        """Move one EM slice plane to a voxel index and swap in the matching texture."""
        from pxr import Gf, Sdf, UsdGeom, UsdShade
        from PIL import Image

        from .ingest import slice_points

        if self._em is None:
            self._em = np.load(os.path.join(self.scene_dir, "em.npy"), mmap_mode="r")
        Z, Y, X = self._em.shape
        vz, vy, vx = self.meta["voxel_nm_zyx"]
        sx, sy, sz = self.meta["size_um_xyz"]
        n = {"z": Z, "y": Y, "x": X}[axis]
        index = int(min(max(index, 0), n - 1))
        if axis == "z":
            img, c = self._em[index], (index + 0.5) * vz / 1000.0
        elif axis == "y":
            img, c = self._em[:, index, :], (index + 0.5) * vy / 1000.0
        else:
            img, c = self._em[:, :, index], (index + 0.5) * vx / 1000.0
        pts = slice_points(axis, c, (sx, sy, sz))
        name = f"{axis}_{index}.png"                             # new file name -> Kit reloads the texture
        path = os.path.join(self.scene_dir, "slices", name)
        if not os.path.isfile(path):
            a = np.flipud(np.asarray(img))
            Image.fromarray(np.repeat(a[..., None], 3, axis=2)).save(path)
        UsdGeom.Mesh(self.stage.GetPrimAtPath(f"/World/Slices/{axis}")).GetPointsAttr().Set([Gf.Vec3f(*p) for p in pts])
        tex = UsdShade.Shader(self.stage.GetPrimAtPath(f"/World/Looks/slice_{axis}/tex"))
        tex.GetInput("file").Set(Sdf.AssetPath(path))
        self.meta["slices_index"][axis] = index
        return index

    # ---------------------------------------------------------------- capture
    def capture(self, settle=4, accum=1):
        """RGB uint8 (H, W, 3). settle: frames after a scene change (measured pipeline delay: 3 stale frames, new image on the 4th). accum: frames averaged to remove RTX grain."""
        for _ in range(max(1, settle)):
            self.app.update()
        a = np.asarray(self._ann.get_data())[..., :3]
        if accum > 1:
            acc = a.astype(np.float32)
            for _ in range(accum - 1):
                self.app.update()
                acc += np.asarray(self._ann.get_data())[..., :3]
            a = (acc / accum + 0.5).astype(np.uint8)
        return a

    def save(self, path, **kw):
        from PIL import Image

        t = time.time()
        img = self.capture(**kw)
        Image.fromarray(img).save(path)
        return round((time.time() - t) * 1000, 1)

    def close(self):
        self.app.close()
