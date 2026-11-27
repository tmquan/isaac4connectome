"""Does Kit's WebRTC livestream start on this host? Headless Isaac Sim with omni.kit.livestream.app enabled; reports
whether the extension loads, which ports the process listens on, and the log lines about streaming and encoding.
No client connects, so this does not prove that frames can be encoded.
    python smoke/probe_livestream.py [seconds to stay up, default 20]"""
import os
import subprocess
import sys
import time

STAY = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
sys.argv = sys.argv[:1] + ["--/exts/omni.kit.livestream.app/primaryStream/streamType=webrtc",
                           "--/exts/omni.kit.livestream.app/primaryStream/signalPort=49100",
                           "--/exts/omni.kit.livestream.app/primaryStream/streamPort=47998",
                           "--/app/livestream/allowResize=true"]
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1280, "height": 720})
import carb
import omni.kit.app

st = carb.settings.get_settings()
mgr = omni.kit.app.get_app().get_extension_manager()
for ext in ("omni.kit.livestream.core", "omni.kit.livestream.webrtc", "omni.kit.livestream.app"):
    ok = mgr.set_extension_enabled_immediate(ext, True)
    print(f"[probe] enable {ext}: {ok}", flush=True)
t0 = time.time()
while time.time() - t0 < STAY:
    app.update()
pid = os.getpid()
out = subprocess.run("ss -ltnup 2>/dev/null", shell=True, capture_output=True, text=True).stdout
mine = [l for l in out.splitlines() if f"pid={pid}," in l]
print(f"[probe] sockets listening in this process ({len(mine)}):", flush=True)
for l in mine:
    f = l.split()
    print("[probe]   ", f[0], f[4] if len(f) > 4 else l, flush=True)
log = st.get("/log/file")
print("[probe] kit log:", log, flush=True)
if log and os.path.isfile(log):
    keys = ("livestream", "webrtc", "nvenc", "encoder", "streamsdk", "nvst", "stream server", "signal")
    hits = [l.rstrip() for l in open(log, errors="replace") if any(k in l.lower() for k in keys)]
    print(f"[probe] {len(hits)} log lines on streaming; errors and warnings first:", flush=True)
    bad = [l for l in hits if "[Error]" in l or "[Warning]" in l or "[Fatal]" in l]
    for l in bad[:25]:
        print("[probe] LOG", l[:260], flush=True)
    for l in [l for l in hits if l not in bad][-12:]:
        print("[probe] log", l[:260], flush=True)
print("[probe] done", flush=True)
app.close()
