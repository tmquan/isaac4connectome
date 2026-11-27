"""Tiny HTTP client for the render server (stdlib only, runs anywhere).

One persistent connection per Client (HTTP/1.1 keep-alive). call() returns the JSON result; call_image() asks for
the image in the reply itself, so a view costs one request and no file has to be fetched afterwards.
"""
import http.client
import json
import os
import socket
import threading
import urllib.parse
import urllib.request


class Client:
    def __init__(self, url=None, timeout=900):
        self.url = (url or os.environ.get("I4C_URL") or "http://127.0.0.1:8765").rstrip("/")
        u = urllib.parse.urlparse(self.url)
        self._host, self._port, self._timeout = u.hostname, u.port or 80, timeout
        self._conn = None
        self._lock = threading.Lock()

    def _request(self, method, path, body=None):
        """-> (status, headers, body bytes). Reconnects once when a kept-alive connection has gone stale."""
        with self._lock:
            while True:
                fresh = self._conn is None
                try:
                    if fresh:
                        self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)
                        self._conn.connect()
                        self._conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
                    r = self._conn.getresponse()
                    return r.status, r.headers, r.read()
                except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError):
                    self._conn.close()
                    self._conn = None
                    if fresh:
                        raise
                except Exception:
                    if self._conn is not None:
                        self._conn.close()
                    self._conn = None
                    raise

    @staticmethod
    def _result(out):
        if not out.get("ok"):
            raise RuntimeError(out.get("error", "error") + "\n" + out.get("trace", ""))
        return out["result"]

    def call(self, cmd, **args):
        _, _, raw = self._request("POST", "/call", json.dumps({"cmd": cmd, "args": args}).encode())
        return self._result(json.loads(raw))

    def call_image(self, cmd, **args):
        """For render / render_volume: -> (image bytes, result dict) in one request. Pass save=False to skip the file.
        With fmt="raw" the bytes are RGB rows: np.frombuffer(data, np.uint8).reshape(result["height"], result["width"], 3)."""
        _, headers, raw = self._request("POST", "/call", json.dumps({"cmd": cmd, "args": args, "inline": True}).encode())
        if headers.get("X-I4C-Result") is None:
            out = json.loads(raw)
            if out.get("ok") and isinstance(out.get("result"), dict) and out["result"].get("path"):   # server without inline replies
                return self.image(out["result"]["path"]), out["result"]
            return None, self._result(out)
        return raw, self._result(json.loads(headers["X-I4C-Result"]))

    def image(self, path) -> bytes:
        _, _, raw = self._request("GET", "/image?path=" + urllib.parse.quote(path))
        return raw

    def healthy(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=3) as r:
                return json.loads(r.read()).get("ok", False)
        except Exception:
            return False
