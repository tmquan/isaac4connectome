#!/usr/bin/env bash
# Fast path round: slices + synapse markers in the Warp volume renderer, jpg vs png, synapse filtering, MCP check.
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
bash jobs/08_agent_demo.sh "${1:-cremi3d,snemi3d}" 1280x720 2>&1 | grep -vE '^mcp |^mcp\.server|introspection|_loop'
echo; echo "=== MCP client check ==="
OUT="$HOME/isaac4connectome/out/mcp"; mkdir -p "$OUT"; rm -rf "$OUT"/*
PORT=8765; export I4C_URL="http://127.0.0.1:$PORT"
python -m i4c.server --port $PORT --out "$OUT/renders" > "$OUT/server.kit.log" 2>&1 &
SP=$!
for i in $(seq 1 90); do grep -q '^\[i4c\] READY' "$OUT/server.kit.log" && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
grep -q '^\[i4c\] READY' "$OUT/server.kit.log" || { echo "server failed to start"; tail -30 "$OUT/server.kit.log"; exit 1; }
timeout 600 python samples/mcp_client_test.py "$OUT" 2>&1 | tail -40; echo "mcp test exit=${PIPESTATUS[0]}"
curl -s -m 10 -X POST "$I4C_URL/call" -d '{"cmd":"shutdown"}'; echo
for i in $(seq 1 20); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill $SP 2>/dev/null
rm -f "$OUT/server.kit.log"; rm -f "$OUT"/renders/*mcp_vol* 2>/dev/null
ls "$OUT"
