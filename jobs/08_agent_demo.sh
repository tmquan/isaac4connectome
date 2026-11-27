#!/usr/bin/env bash
# Start the render server, run the agent-style demo on SNEMI3D (on-prem), CREMI3D (on-prem), MICrONS (cloud), stop it.
# Usage: bash jobs/08_agent_demo.sh [only] [res]     e.g. "snemi3d,cremi3d,microns" 1280x720
ONLY="${1:-snemi3d,cremi3d,microns}"; RES="${2:-1280x720}"
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
OUT="$HOME/isaac4connectome/out/demo"; mkdir -p "$OUT"; rm -rf "$OUT"/*
PORT=8765
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
python - <<'EOF'
import importlib.metadata as md, mcp, pkgutil
print("mcp", md.version("mcp"), "submodules:", sorted(m.name for m in pkgutil.iter_modules(mcp.__path__)))
try:
    import mcp.server as s; print("mcp.server:", sorted(m.name for m in pkgutil.iter_modules(s.__path__)))
    from mcp.server.fastmcp import FastMCP; import inspect
    print("FastMCP.__init__", str(inspect.signature(FastMCP.__init__))[:400]); print("FastMCP.run", inspect.signature(FastMCP.run))
except Exception as e: print("mcp introspection:", repr(e)[:300])
EOF
# re-ingest on-prem scenes so they carry the new analytics tables (contacts, synapses, em/seg arrays)
for sc in "snemi3d AC4" "cremi3d A"; do set -- $sc
  case ",$ONLY," in *",$1,"*) python -m i4c.ingest $1 $2 2>&1 | grep -E '^\[i4c\] scene|Traceback|Error' | cut -c1-400 ;; esac
done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && { echo "port $PORT already in use - stopping old server"; curl -s -m 5 -X POST "http://127.0.0.1:$PORT/call" -d '{"cmd":"shutdown"}'; sleep 5; }
python -m i4c.server --port $PORT --res "$RES" --out "$OUT/renders" > "$OUT/server.kit.log" 2>&1 &
SP=$!
for i in $(seq 1 90); do grep -q '^\[i4c\] READY' "$OUT/server.kit.log" && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
grep -E '^\[i4c\]' "$OUT/server.kit.log" || { echo "server failed to start"; tail -30 "$OUT/server.kit.log"; exit 1; }

I4C_FORCE=1 timeout 1500 python samples/agent_demo.py --only "$ONLY" --report "$OUT/report.json"; rc=$?
echo "demo exit=$rc"
curl -s -m 10 -X POST "http://127.0.0.1:$PORT/call" -d '{"cmd":"shutdown"}'; echo
for i in $(seq 1 20); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill $SP 2>/dev/null
grep -E 'Traceback|\[Error\]' "$OUT/server.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -8 | cut -c1-240
grep -vE "$SPAM" "$OUT/server.kit.log" > "$OUT/server.log"; rm -f "$OUT/server.kit.log"
ls "$OUT/renders" | grep -v loop
