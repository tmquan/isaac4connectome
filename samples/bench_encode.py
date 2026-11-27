"""Image encoders for the fast view, on one real frame from the Warp volume renderer (no Isaac Sim process needed).
    python samples/bench_encode.py --scene ~/data/i4c_cache/cremi3d_A --out out/overhead
Prints median ms over 60 encodes and the size of the result for each encoder that is installed.
"""
import argparse
import io
import json
import os
import statistics as st
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402

from i4c.volren import VolumeRenderer  # noqa: E402

scene = os.path.expanduser(a.scene)
meta = json.load(open(os.path.join(scene, "meta.json")))
vr = VolumeRenderer(scene, meta)
sx, sy, sz = meta["size_um_xyz"]
c = np.array([sx, sy, sz]) / 2
eye = (c + np.array([1.0, -1.0, 0.7]) * 1.6 * float(np.linalg.norm([sx, sy, sz]))).tolist()
img = vr.render(eye, c.tolist(), 1280, 720, mode="seg")
ts = []
for _ in range(60):
    t = time.perf_counter()
    img = vr.render(eye, c.tolist(), 1280, 720, mode="seg")
    ts.append((time.perf_counter() - t) * 1000)
print(f"[i4c] warp {wp.__version__}: render (kernel + readback) median {st.median(ts):.2f} ms, frame {img.shape} {img.dtype} mean={img.mean():.1f}", flush=True)
img = np.ascontiguousarray(img)
res = {}


def bench(label, fn, n=60):
    try:
        data = fn()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            data = fn()
            ts.append((time.perf_counter() - t) * 1000)
        res[label] = {"ms": round(st.median(ts), 2), "kB": round(len(data) / 1024, 1)}
        print(f"  {label:<44s} {st.median(ts):7.2f} ms  {len(data) / 1024:7.1f} kB", flush=True)
        return data
    except Exception as e:
        print(f"  {label:<44s} unavailable: {type(e).__name__}: {str(e)[:160]}", flush=True)


def pil(fmt, **kw):
    b = io.BytesIO()
    Image.fromarray(img).save(b, fmt, **kw)
    return b.getvalue()


def pil_file(path, **kw):
    Image.fromarray(img).save(path, **kw)
    with open(path, "rb") as f:
        return f.read()


bench("PIL png compress_level=1 (memory)", lambda: pil("PNG", compress_level=1))
bench("PIL jpeg q90 -> file (as in job 13)", lambda: pil_file(os.path.join(a.out, "_enc.jpg"), quality=90))
ref = bench("PIL jpeg q90 (memory)", lambda: pil("JPEG", quality=90))
bench("PIL jpeg q80 (memory)", lambda: pil("JPEG", quality=80))
try:
    import simplejpeg

    for q in (90, 80):
        bench(f"simplejpeg q{q} 4:2:0", lambda q=q: simplejpeg.encode_jpeg(img, quality=q, colorspace="RGB", colorsubsampling="420"))
    out = bench("simplejpeg q90 4:2:0 fastdct", lambda: simplejpeg.encode_jpeg(img, quality=90, colorspace="RGB", colorsubsampling="420", fastdct=True))
    bench("simplejpeg q90 4:4:4", lambda: simplejpeg.encode_jpeg(img, quality=90, colorspace="RGB", colorsubsampling="444"))
    if out:
        with open(os.path.join(a.out, "encode_simplejpeg_q90.jpg"), "wb") as f:
            f.write(out)
        d = np.asarray(Image.open(io.BytesIO(out)).convert("RGB")).astype(np.float32) - img
        d2 = np.asarray(Image.open(io.BytesIO(ref)).convert("RGB")).astype(np.float32) - img
        print(f"  PSNR vs frame: simplejpeg q90 fastdct {10 * np.log10(255 ** 2 / (d ** 2).mean()):.1f} dB, PIL q90 {10 * np.log10(255 ** 2 / (d2 ** 2).mean()):.1f} dB", flush=True)
except ImportError:
    print("  simplejpeg not installed", flush=True)
try:
    import cv2

    bgr = np.ascontiguousarray(img[..., ::-1])
    bench("cv2.imencode jpg q90 (BGR ready)", lambda: cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
except ImportError:
    print("  cv2 not installed", flush=True)
try:
    import torch
    import torchvision.io as tio

    if torch.cuda.is_available():
        def tv_gpu():
            x = torch.from_numpy(img).cuda().permute(2, 0, 1).contiguous()
            return tio.encode_jpeg(x, quality=90).cpu().numpy().tobytes()

        bench("torchvision nvJPEG q90 (upload + encode + download)", tv_gpu)
        xg = torch.from_numpy(img).cuda().permute(2, 0, 1).contiguous()
        bench("torchvision nvJPEG q90 (frame already on GPU)", lambda: tio.encode_jpeg(xg, quality=90).cpu().numpy().tobytes())
except Exception as e:
    print(f"  torchvision GPU encode unavailable: {type(e).__name__}: {str(e)[:160]}", flush=True)
try:
    os.remove(os.path.join(a.out, "_enc.jpg"))
except OSError:
    pass
with open(os.path.join(a.out, "encoders.json"), "w") as f:
    json.dump(res, f, indent=1)
