#!/usr/bin/env bash
# Start (or restart) the render server in a detached tmux session on this host.
# Usage: bash jobs/10_serve.sh [res] [dataset:name]      e.g. 1280x720 cremi3d:A
RES="${1:-1280x720}"; LOAD="${2:-}"
cd "$HOME/isaac4connectome"; mkdir -p out/server
tmux kill-session -t i4c 2>/dev/null; sleep 1
tmux new-session -d -s i4c "source scripts/activate.sh && python -m i4c.server --port 8765 --res $RES ${LOAD:+--load $LOAD} 2>&1 | grep --line-buffered -vE 'NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed' > out/server/server.log"
for i in $(seq 1 120); do grep -q '^\[i4c\] READY' out/server/server.log 2>/dev/null && break; sleep 1; done
grep -E '^\[i4c\]' out/server/server.log || { echo "server did not come up"; tail -20 out/server/server.log; exit 1; }
curl -s -m 5 http://127.0.0.1:8765/health; echo
echo "stop with: tmux kill-session -t i4c"
