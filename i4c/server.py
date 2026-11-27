"""Render server: one Isaac Sim process, commands over local HTTP (JSON).

    python -m i4c.server --port 8765 [--res 1280x720] [--load snemi3d:AC4]

    POST /call   {"cmd": "render", "args": {...}}  ->  {"ok": true, "result": {...}, "ms": 12.3}
    POST /call   {"cmd": "render_volume", "args": {...}, "inline": true}
                 ->  the image itself (image/jpeg or image/png); the JSON reply travels in the X-I4C-Result header
    GET  /image?path=<path returned by render>
    GET  /health
    GET  /data?cmd=local_meshes&args=<json>&v=<scene version>
                 ->  binary data for a client that draws the scene itself (simplified meshes, skeletons, blobs,
                     EM sections); gzip, cacheable for a week: the viewer downloads each selection once
    GET  /            the browser viewer (i4c/viewer.html): orbit, zoom, neuron selection, slices; it calls POST /call

Kit must own the main thread, so HTTP handlers only enqueue; the main loop executes commands between frames.
While no command arrives the loop draws an idle RTX frame every --idle-s seconds. Keep that interval long: an idle
frame occupies the GPU, and a fast view that lands behind it waits for it (measured on a shared GPU: 30-40 ms per
spaced render_volume call with a frame every 0.05 s, 5 ms with one every 0.5 s or 2 s; RTX renders after a pause
were also faster). Running the volume renderer on a second thread did not help, the GPU serialises the two.
Connections are HTTP/1.1 keep-alive. Binds to 127.0.0.1: reach it from another machine through an SSH tunnel.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import queue
import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


DATA_COMMANDS = ("local_meshes", "local_shapes", "local_slice")   # binary replies a browser may cache (GET /data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--out", default=os.path.expanduser("~/isaac4connectome/out/server"))
    ap.add_argument("--load", default="", help="dataset:name to open at startup")
    ap.add_argument("--idle-s", type=float, default=2.0, help="draw an idle RTX frame after this many seconds without a command")
    a, _ = ap.parse_known_args()
    W, H = (int(x) for x in a.res.split("x"))

    from .env import Env
    from .sim import Session

    session = Session(W, H)
    env = Env(session, a.out)
    env.idle_s = a.idle_s
    q: queue.Queue = queue.Queue()
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"                           # keep-alive: no TCP handshake per call

        def setup(self):
            super().setup()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json", extra=""):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            head = (f"HTTP/1.1 {code} {'OK' if code == 200 else 'Error'}\r\nContent-Type: {ctype}\r\n"
                    f"Content-Length: {len(data)}\r\nConnection: {'close' if self.close_connection else 'keep-alive'}\r\n{extra}\r\n")
            self.wfile.write(head.encode("latin-1") + data)     # one write: headers and body leave together

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/health":
                return self._send(200, {"ok": True, "scene": session.meta["scene"] if session.meta else None})
            if u.path in ("/", "/viewer"):
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8", "Cache-Control: no-store\r\n")
            if u.path == "/favicon.ico":
                return self._send(200, b"", "image/x-icon", "Cache-Control: max-age=604800\r\n")
            if u.path == "/image":
                p = os.path.realpath(parse_qs(u.query).get("path", [""])[0])
                if p.startswith(os.path.realpath(a.out) + os.sep) and p.endswith((".png", ".jpg")) and os.path.isfile(p):
                    with open(p, "rb") as f:
                        return self._send(200, f.read(), "image/png" if p.endswith(".png") else "image/jpeg")
                return self._send(404, {"ok": False, "error": "not found"})
            if u.path == "/data":                               # data a client keeps: local_meshes | local_shapes | local_slice
                qs = parse_qs(u.query)
                cmd = qs.get("cmd", [""])[0]
                if cmd not in DATA_COMMANDS:
                    return self._send(404, {"ok": False, "error": "not a data command"})
                try:
                    fut: cf.Future = cf.Future()
                    q.put((cmd, json.loads(qs.get("args", ["{}"])[0]), fut))
                    out = fut.result(timeout=900)
                    if not out.get("ok"):
                        return self._send(500, out)
                    data, mime = out["result"].pop("_image")
                    extra = "Cache-Control: private, max-age=604800, immutable\r\n"     # the URL carries the scene version
                    if mime == "application/octet-stream" and "gzip" in self.headers.get("Accept-Encoding", ""):
                        out["result"]["raw_bytes"] = len(data)
                        data = gzip.compress(data, 1)
                        extra += "Content-Encoding: gzip\r\n"
                    out["result"]["sent_bytes"] = len(data)
                    return self._send(200, data, mime, extra + "X-I4C-Result: " + json.dumps(out, separators=(",", ":")) + "\r\n")
                except Exception as e:
                    return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            self._send(404, {"ok": False, "error": "unknown path"})

        def do_POST(self):
            if urlparse(self.path).path != "/call":
                return self._send(404, {"ok": False, "error": "unknown path"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                fut: cf.Future = cf.Future()
                q.put((req.get("cmd"), req.get("args") or {}, fut))
                out = fut.result(timeout=900)
                image = out["result"].pop("_image", None) if isinstance(out.get("result"), dict) else None
                if image and req.get("inline"):
                    return self._send(200, image[0], image[1], "X-I4C-Result: " + json.dumps(out, separators=(",", ":")) + "\r\n")
                self._send(200, out)
            except Exception as e:
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def run(cmd, args):
        t = time.time()
        try:
            if cmd == "shutdown":
                stop.set()
                return {"ok": True, "result": "bye", "ms": 0.0}
            return {"ok": True, "result": env.call(cmd, args), "ms": round((time.time() - t) * 1000, 2)}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1200:]}

    if a.load:
        ds, name = a.load.split(":", 1)
        print("[i4c] preload", json.dumps(run("load_scene", {"dataset": ds, "name": name}))[:400], flush=True)
    print(f"[i4c] READY http://{a.host}:{a.port} boot_s={session.boot_s} idle_s={a.idle_s}", flush=True)
    try:
        while not stop.is_set():
            try:
                cmd, args, fut = q.get(timeout=a.idle_s)
            except queue.Empty:
                session.app.update()                    # idle frame: Kit housekeeping, renderer stays warm
                continue
            fut.set_result(run(cmd, args))
    finally:
        httpd.shutdown()
        session.close()


if __name__ == "__main__":
    main()
