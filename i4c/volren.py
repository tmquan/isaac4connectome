"""GPU direct volume rendering of EM + segmentation with NVIDIA Warp (front-to-back ray marching on dense grids).

Modes
  em  : membranes (dark EM) glow on a dark background, transfer function ramp lo..hi on (1 - intensity)
  seg : each visible segment is drawn in its colour, textured by EM intensity; `ids` isolates neurons

The camera matches i4c.sim.Session (same eye / target / field of view), so volume and mesh renders line up.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .ingest import color_for
from .sim import look_at

_K = {}


def _kernels():
    """Build Warp kernels lazily (Warp must be imported after Kit has started when running inside Isaac Sim)."""
    if _K:
        return _K
    import warp as wp

    @wp.func
    def slab(o: float, d: float, hi: float) -> wp.vec2:
        if wp.abs(d) < 1.0e-9:
            if o < 0.0 or o > hi:
                return wp.vec2(1.0e30, -1.0e30)
            return wp.vec2(-1.0e30, 1.0e30)
        t0 = (0.0 - o) / d
        t1 = (hi - o) / d
        return wp.vec2(wp.min(t0, t1), wp.max(t0, t1))

    @wp.func
    def em_at(em: wp.array3d(dtype=wp.uint8), xin: float, yin: float, zin: float) -> float:
        nz = em.shape[0]
        ny = em.shape[1]
        nx = em.shape[2]
        x = wp.clamp(xin, 0.0, float(nx - 1))
        y = wp.clamp(yin, 0.0, float(ny - 1))
        z = wp.clamp(zin, 0.0, float(nz - 1))
        x0 = int(wp.floor(x))
        y0 = int(wp.floor(y))
        z0 = int(wp.floor(z))
        x1 = wp.min(x0 + 1, nx - 1)
        y1 = wp.min(y0 + 1, ny - 1)
        z1 = wp.min(z0 + 1, nz - 1)
        fx = x - float(x0)
        fy = y - float(y0)
        fz = z - float(z0)
        c00 = float(em[z0, y0, x0]) * (1.0 - fx) + float(em[z0, y0, x1]) * fx
        c01 = float(em[z0, y1, x0]) * (1.0 - fx) + float(em[z0, y1, x1]) * fx
        c10 = float(em[z1, y0, x0]) * (1.0 - fx) + float(em[z1, y0, x1]) * fx
        c11 = float(em[z1, y1, x0]) * (1.0 - fx) + float(em[z1, y1, x1]) * fx
        c0 = c00 * (1.0 - fy) + c01 * fy
        c1 = c10 * (1.0 - fy) + c11 * fy
        return (c0 * (1.0 - fz) + c1 * fz) / 255.0

    @wp.kernel
    def raymarch(
        em: wp.array3d(dtype=wp.uint8),
        seg: wp.array3d(dtype=wp.int32),
        lut: wp.array(dtype=wp.vec4),
        mode: int,
        eye: wp.vec3,
        right: wp.vec3,
        up: wp.vec3,
        fwd: wp.vec3,
        tan_h: float,
        tan_v: float,
        size: wp.vec3,
        vox_per_um: wp.vec3,
        dt: float,
        max_steps: int,
        lo: float,
        hi: float,
        sigma: float,
        bg: wp.vec3,
        planes: wp.vec3,
        plane_on: wp.vec3,
        syn_pos: wp.array(dtype=wp.vec3),
        syn_col: wp.array(dtype=wp.vec3),
        n_syn: int,
        syn_r: float,
        out: wp.array2d(dtype=wp.vec3ub),
    ):
        j, i = wp.tid()
        h = out.shape[0]
        w = out.shape[1]
        u = (2.0 * (float(i) + 0.5) / float(w) - 1.0) * tan_h
        v = (1.0 - 2.0 * (float(j) + 0.5) / float(h)) * tan_v
        d = wp.normalize(fwd + right * u + up * v)
        sx = slab(eye[0], d[0], size[0])
        sy = slab(eye[1], d[1], size[1])
        sz = slab(eye[2], d[2], size[2])
        tmin = wp.max(wp.max(sx[0], sy[0]), wp.max(sz[0], 0.0))
        tmax = wp.min(wp.min(sx[1], sy[1]), sz[1])
        col = wp.vec3(0.0, 0.0, 0.0)
        alpha = float(0.0)
        if tmax > tmin:
            # nearest opaque surface along the ray: an EM slice plane (kind 1) or a synapse marker (kind 2)
            t_op = float(tmax)
            kind = int(0)
            ksyn = int(0)
            if plane_on[0] > 0.5 and wp.abs(d[0]) > 1.0e-9:
                tp = (planes[0] - eye[0]) / d[0]
                if tp > tmin and tp < t_op:
                    t_op = tp
                    kind = 1
            if plane_on[1] > 0.5 and wp.abs(d[1]) > 1.0e-9:
                tp = (planes[1] - eye[1]) / d[1]
                if tp > tmin and tp < t_op:
                    t_op = tp
                    kind = 1
            if plane_on[2] > 0.5 and wp.abs(d[2]) > 1.0e-9:
                tp = (planes[2] - eye[2]) / d[2]
                if tp > tmin and tp < t_op:
                    t_op = tp
                    kind = 1
            for k in range(n_syn):
                oc = eye - syn_pos[k]
                b = wp.dot(oc, d)
                disc = b * b - (wp.dot(oc, oc) - syn_r * syn_r)
                if disc > 0.0:
                    ts = -b - wp.sqrt(disc)
                    if ts > tmin and ts < t_op:
                        t_op = ts
                        kind = 2
                        ksyn = k
            # jitter the start by a per-pixel hash to hide banding
            jit = wp.randf(wp.rand_init(j * 7919 + i))
            t = tmin + jit * dt
            nz = seg.shape[0]
            ny = seg.shape[1]
            nx = seg.shape[2]
            for _s in range(max_steps):
                if t > t_op or alpha > 0.985:
                    break
                p = eye + d * t
                x = p[0] * vox_per_um[0] - 0.5
                y = p[1] * vox_per_um[1] - 0.5
                z = p[2] * vox_per_um[2] - 0.5
                e = em_at(em, x, y, z)
                a = float(0.0)
                c = wp.vec3(0.0, 0.0, 0.0)
                if mode == 0:
                    m = wp.clamp((1.0 - e - lo) / (hi - lo), 0.0, 1.0)
                    a = 1.0 - wp.exp(-sigma * m * dt)
                    c = wp.vec3(0.55 + 0.45 * m, 0.75 + 0.25 * m, 1.0)
                else:
                    xi = wp.clamp(int(x + 0.5), 0, nx - 1)
                    yi = wp.clamp(int(y + 0.5), 0, ny - 1)
                    zi = wp.clamp(int(z + 0.5), 0, nz - 1)
                    l = lut[seg[zi, yi, xi]]
                    if l[3] > 0.0:
                        a = 1.0 - wp.exp(-sigma * l[3] * dt)
                        shade = 0.35 + 0.65 * e
                        c = wp.vec3(l[0] * shade, l[1] * shade, l[2] * shade)
                col = col + c * (a * (1.0 - alpha))
                alpha = alpha + a * (1.0 - alpha)
                t = t + dt
            if kind > 0 and alpha < 0.985:
                ph = eye + d * t_op
                co = wp.vec3(0.0, 0.0, 0.0)
                if kind == 1:
                    g = em_at(em, ph[0] * vox_per_um[0] - 0.5, ph[1] * vox_per_um[1] - 0.5, ph[2] * vox_per_um[2] - 0.5)
                    co = wp.vec3(g, g, g)
                else:
                    nrm = wp.normalize(ph - syn_pos[ksyn])
                    co = syn_col[ksyn] * (0.35 + 0.65 * wp.abs(wp.dot(nrm, d)))
                col = col + co * (1.0 - alpha)
                alpha = 1.0
        col = col + bg * (1.0 - alpha)
        # 8-bit in the kernel: a quarter of the bytes to read back and no conversion pass on the CPU
        out[j, i] = wp.vec3ub(wp.uint8(wp.clamp(col[0], 0.0, 1.0) * 255.0 + 0.5),
                              wp.uint8(wp.clamp(col[1], 0.0, 1.0) * 255.0 + 0.5),
                              wp.uint8(wp.clamp(col[2], 0.0, 1.0) * 255.0 + 0.5))

    _K.update(wp=wp, raymarch=raymarch, slab=slab, em_at=em_at)
    return _K


def _shape_kernel():
    """The ray-casting kernel for skeleton tubes and blob ellipsoids. Built on first use and apart from the volume
    kernel, so that a problem here cannot affect the voxel view."""
    if "raycast" in _K:
        return _K["raycast"]
    k = _kernels()
    wp, slab, em_at = k["wp"], k["slab"], k["em_at"]

    @wp.kernel
    def raycast(
        mesh: wp.uint64,
        tri: wp.array(dtype=wp.int32),
        vnorm: wp.array(dtype=wp.vec3),
        fcol: wp.array(dtype=wp.vec3),
        em: wp.array3d(dtype=wp.uint8),
        eye: wp.vec3,
        right: wp.vec3,
        up: wp.vec3,
        fwd: wp.vec3,
        tan_h: float,
        tan_v: float,
        size: wp.vec3,
        vox_per_um: wp.vec3,
        bg: wp.vec3,
        planes: wp.vec3,
        plane_on: wp.vec3,
        syn_pos: wp.array(dtype=wp.vec3),
        syn_col: wp.array(dtype=wp.vec3),
        n_syn: int,
        syn_r: float,
        out: wp.array2d(dtype=wp.vec3ub),
    ):
        # nearest of: a triangle of the shape mesh (kind 3), an EM slice plane (1), a synapse marker (2)
        j, i = wp.tid()
        h = out.shape[0]
        w = out.shape[1]
        u = (2.0 * (float(i) + 0.5) / float(w) - 1.0) * tan_h
        v = (1.0 - 2.0 * (float(j) + 0.5) / float(h)) * tan_v
        d = wp.normalize(fwd + right * u + up * v)
        t_best = float(1.0e30)
        kind = int(0)
        ksyn = int(0)
        q = wp.mesh_query_ray(mesh, eye, d, 1.0e6)
        if q.result:
            t_best = q.t
            kind = 3
        sx = slab(eye[0], d[0], size[0])
        sy = slab(eye[1], d[1], size[1])
        sz = slab(eye[2], d[2], size[2])
        tmin = wp.max(wp.max(sx[0], sy[0]), wp.max(sz[0], 0.0))
        tmax = wp.min(wp.min(sx[1], sy[1]), sz[1])
        if tmax > tmin:
            if plane_on[0] > 0.5 and wp.abs(d[0]) > 1.0e-9:
                tp = (planes[0] - eye[0]) / d[0]
                if tp > tmin and tp < tmax and tp < t_best:
                    t_best = tp
                    kind = 1
            if plane_on[1] > 0.5 and wp.abs(d[1]) > 1.0e-9:
                tp = (planes[1] - eye[1]) / d[1]
                if tp > tmin and tp < tmax and tp < t_best:
                    t_best = tp
                    kind = 1
            if plane_on[2] > 0.5 and wp.abs(d[2]) > 1.0e-9:
                tp = (planes[2] - eye[2]) / d[2]
                if tp > tmin and tp < tmax and tp < t_best:
                    t_best = tp
                    kind = 1
        for k in range(n_syn):
            oc = eye - syn_pos[k]
            b = wp.dot(oc, d)
            disc = b * b - (wp.dot(oc, oc) - syn_r * syn_r)
            if disc > 0.0:
                ts = -b - wp.sqrt(disc)
                if ts > 0.0 and ts < t_best:
                    t_best = ts
                    kind = 2
                    ksyn = k
        col = bg
        if kind == 1:
            ph = eye + d * t_best
            g = em_at(em, ph[0] * vox_per_um[0] - 0.5, ph[1] * vox_per_um[1] - 0.5, ph[2] * vox_per_um[2] - 0.5)
            col = wp.vec3(g, g, g)
        if kind == 2:
            nrm = wp.normalize(eye + d * t_best - syn_pos[ksyn])
            col = syn_col[ksyn] * (0.35 + 0.65 * wp.abs(wp.dot(nrm, d)))
        if kind == 3:
            f = q.face
            n = wp.normalize(vnorm[tri[3 * f]] * q.u + vnorm[tri[3 * f + 1]] * q.v + vnorm[tri[3 * f + 2]] * (1.0 - q.u - q.v))
            col = fcol[f] * (0.25 + 0.75 * wp.abs(wp.dot(n, d)))
        out[j, i] = wp.vec3ub(wp.uint8(wp.clamp(col[0], 0.0, 1.0) * 255.0 + 0.5),
                              wp.uint8(wp.clamp(col[1], 0.0, 1.0) * 255.0 + 0.5),
                              wp.uint8(wp.clamp(col[2], 0.0, 1.0) * 255.0 + 0.5))

    _K["raycast"] = raycast
    return raycast


class VolumeRenderer:
    def __init__(self, scene_dir, meta, device=None):
        import fastremap

        k = _kernels()
        wp = k["wp"]
        self.wp = wp
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        t = time.time()
        em = np.ascontiguousarray(np.load(os.path.join(scene_dir, "em.npy"), mmap_mode="r"))
        seg = np.load(os.path.join(scene_dir, "seg.npy"), mmap_mode="r")
        comp, mapping = fastremap.renumber(np.ascontiguousarray(seg), preserve_zero=True, in_place=False)
        self.cid = {int(o): int(n) for o, n in mapping.items()}          # original id -> compact label
        self.n_labels = int(max(self.cid.values(), default=0)) + 1
        self.em = wp.array(em, dtype=wp.uint8, device=self.device)
        self.seg = wp.array(np.ascontiguousarray(comp.astype(np.int32)), dtype=wp.int32, device=self.device)
        self.meta = meta
        self.kept = [n["id"] for n in meta["neurons"]]
        self.size = tuple(float(x) for x in meta["size_um_xyz"])
        vz, vy, vx = meta["voxel_nm_zyx"]
        self.vox_per_um = (1000.0 / vx, 1000.0 / vy, 1000.0 / vz)
        self._lut_key = None
        self._lut = None
        self._out = {}
        self._syn_key = None
        self._syn = None
        self._shape = {}                                           # selection key -> shape mesh on the GPU
        self.last = {}                                             # stage timings of the last render (ms)
        self.voxel_um_xyz = (vx / 1000.0, vy / 1000.0, vz / 1000.0)
        self.load_s = round(time.time() - t, 2)

    def _lut_for(self, ids):
        key = tuple(sorted(int(i) for i in ids)) if ids else None
        if key != self._lut_key or self._lut is None:
            lut = np.zeros((self.n_labels, 4), dtype=np.float32)
            for i in (key if key is not None else self.kept):
                c = self.cid.get(int(i))
                if c:
                    lut[c, :3] = color_for(i)
                    lut[c, 3] = 1.0
            self._lut = self.wp.array(lut, dtype=self.wp.vec4, device=self.device)
            self._lut_key = key
        return self._lut

    def _syn_for(self, markers):
        """markers: [(xyz_um, rgb), ...] -> (pos array, colour array, count); always at least one dummy entry."""
        key = tuple((tuple(p), tuple(c)) for p, c in markers) if markers else None
        if key != self._syn_key or self._syn is None:
            wp = self.wp
            pos = np.array([p for p, _ in markers], dtype=np.float32) if markers else np.zeros((1, 3), np.float32)
            col = np.array([c for _, c in markers], dtype=np.float32) if markers else np.zeros((1, 3), np.float32)
            self._syn = (wp.array(pos, dtype=wp.vec3, device=self.device), wp.array(col, dtype=wp.vec3, device=self.device),
                         len(markers) if markers else 0)
            self._syn_key = key
        return self._syn

    def render(self, eye, target, width=1280, height=720, **kw):
        """-> (H, W, 3) uint8 on the CPU. Arguments as for march()."""
        out = self.march(eye, target, width, height, **kw)
        t = time.perf_counter()
        img = out.numpy()
        self.last["readback_ms"] = round((time.perf_counter() - t) * 1000, 2)
        return img

    def march(self, eye, target, width=1280, height=720, mode="em", ids=None, focal=50.0, haperture=20.955,
              steps=400, lo=0.35, hi=0.75, sigma=None, bg=(0.02, 0.02, 0.03), up=(0.0, 0.0, 1.0),
              slices=None, markers=None, marker_radius=0.06):
        """-> the frame as a Warp array (H, W) of vec3ub that stays on the GPU (reused by the next call).
        sigma: extinction per micrometre (default 4 for em, 60 for seg).
        slices: {"x"|"y"|"z": voxel index} EM planes to draw. markers: [(xyz_um, rgb)] opaque spheres."""
        wp = self.wp
        m = look_at(eye, target, up)
        right, upv, fwd = m[0, :3], m[1, :3], -m[2, :3]
        tan_h = haperture / (2.0 * focal)
        tan_v = tan_h * height / width
        diag = math.sqrt(sum(s * s for s in self.size))
        dt = diag / float(steps)
        mode_i = 0 if mode == "em" else 1
        if sigma is None:
            sigma = 4.0 if mode_i == 0 else 60.0
        if mode_i == 1 and bg == (0.02, 0.02, 0.03):
            bg = (0.84, 0.84, 0.84)
        planes, plane_on = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        for k, ax in enumerate("xyz"):
            if slices and ax in slices:
                planes[k] = (float(slices[ax]) + 0.5) * self.voxel_um_xyz[k]
                plane_on[k] = 1.0
        syn_pos, syn_col, n_syn = self._syn_for(markers)
        out = self._out.get((height, width))
        if out is None:
            out = self._out[(height, width)] = wp.zeros((height, width), dtype=wp.vec3ub, device=self.device)
        t0 = time.perf_counter()
        wp.launch(_K["raymarch"], dim=(height, width), device=self.device, inputs=[
            self.em, self.seg, self._lut_for(ids), mode_i,
            wp.vec3(*map(float, eye)), wp.vec3(*right.tolist()), wp.vec3(*upv.tolist()), wp.vec3(*fwd.tolist()),
            float(tan_h), float(tan_v), wp.vec3(*self.size), wp.vec3(*self.vox_per_um),
            float(dt), int(steps) + 2, float(lo), float(hi), float(sigma), wp.vec3(*map(float, bg)),
            wp.vec3(*planes), wp.vec3(*plane_on), syn_pos, syn_col, int(n_syn), float(marker_radius), out])
        wp.synchronize_device(self.device)
        self.last = {"march_ms": round((time.perf_counter() - t0) * 1000, 2)}
        return out

    def shape_mesh(self, key, build):
        """Triangles of a selection (skeleton tubes, blob ellipsoids) as a Warp mesh, cached by key.
        build() -> (V, F, N, C): vertices (um), triangles, vertex normals, one colour per triangle."""
        hit = self._shape.get(key)
        if hit is None:
            wp = self.wp
            t = time.perf_counter()
            V, F, N, C = build()
            if len(F) == 0:
                raise ValueError("nothing to draw: the selected neurons have no skeleton or blobs")
            idx = wp.array(np.ascontiguousarray(F.reshape(-1)), dtype=wp.int32, device=self.device)
            mesh = wp.Mesh(points=wp.array(np.ascontiguousarray(V), dtype=wp.vec3, device=self.device), indices=idx)
            hit = {"mesh": mesh, "tri": idx, "vnorm": wp.array(np.ascontiguousarray(N), dtype=wp.vec3, device=self.device),
                   "fcol": wp.array(np.ascontiguousarray(C), dtype=wp.vec3, device=self.device), "triangles": int(len(F)),
                   "build_ms": round((time.perf_counter() - t) * 1000, 1), "new": True}
            while len(self._shape) >= 6:                           # keep the last few selections
                self._shape.pop(next(iter(self._shape)))
            self._shape[key] = hit
        return hit

    def cast(self, eye, target, width, height, shape, focal=50.0, haperture=20.955, bg=(0.84, 0.84, 0.84),
             up=(0.0, 0.0, 1.0), slices=None, markers=None, marker_radius=0.06):
        """Ray-cast a shape mesh (from shape_mesh) with the camera of march(); EM slice planes and synapse markers
        are drawn in depth order with it. -> the frame as a Warp array (H, W) of vec3ub on the GPU."""
        wp = self.wp
        m = look_at(eye, target, up)
        right, upv, fwd = m[0, :3], m[1, :3], -m[2, :3]
        tan_h = haperture / (2.0 * focal)
        tan_v = tan_h * height / width
        planes, plane_on = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        for k, ax in enumerate("xyz"):
            if slices and ax in slices:
                planes[k] = (float(slices[ax]) + 0.5) * self.voxel_um_xyz[k]
                plane_on[k] = 1.0
        syn_pos, syn_col, n_syn = self._syn_for(markers)
        out = self._out.get((height, width))
        if out is None:
            out = self._out[(height, width)] = wp.zeros((height, width), dtype=wp.vec3ub, device=self.device)
        t0 = time.perf_counter()
        wp.launch(_shape_kernel(), dim=(height, width), device=self.device, inputs=[
            shape["mesh"].id, shape["tri"], shape["vnorm"], shape["fcol"], self.em,
            wp.vec3(*map(float, eye)), wp.vec3(*right.tolist()), wp.vec3(*upv.tolist()), wp.vec3(*fwd.tolist()),
            float(tan_h), float(tan_v), wp.vec3(*self.size), wp.vec3(*self.vox_per_um), wp.vec3(*map(float, bg)),
            wp.vec3(*planes), wp.vec3(*plane_on), syn_pos, syn_col, int(n_syn), float(marker_radius), out])
        wp.synchronize_device(self.device)
        self.last = {"cast_ms": round((time.perf_counter() - t0) * 1000, 2), "triangles": shape["triangles"],
                     "mesh_build_ms": shape["build_ms"] if shape.pop("new", False) else 0.0}
        return out
