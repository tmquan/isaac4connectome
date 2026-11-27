#!/usr/bin/env bash
# Re-ingest (slice shading fix), start the render server, exercise it through a real MCP client over stdio.
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
OUT="$HOME/isaac4connectome/out/mcp"; mkdir -p "$OUT"; rm -rf "$OUT"/*
PORT=8765; export I4C_URL="http://127.0.0.1:$PORT"
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
python -m i4c.ingest cremi3d A 2>&1 | grep -E '^\[i4c\] scene|Traceback|Error' | cut -c1-300
python -m i4c.ingest snemi3d AC4 2>&1 | grep -E '^\[i4c\] scene|Traceback|Error' | cut -c1-300
curl -s -m 3 "$I4C_URL/health" >/dev/null && { curl -s -m 5 -X POST "$I4C_URL/call" -d '{"cmd":"shutdown"}'; sleep 5; }
python -m i4c.server --port $PORT --out "$OUT/renders" > "$OUT/server.kit.log" 2>&1 &
SP=$!
for i in $(seq 1 90); do grep -q '^\[i4c\] READY' "$OUT/server.kit.log" && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
grep -E '^\[i4c\]' "$OUT/server.kit.log" || { echo "server failed to start"; tail -30 "$OUT/server.kit.log"; exit 1; }
timeout 600 python samples/mcp_client_test.py "$OUT" 2>&1 | tail -60; echo "mcp test exit=${PIPESTATUS[0]}"
curl -s -m 10 -X POST "$I4C_URL/call" -d '{"cmd":"shutdown"}'; echo
for i in $(seq 1 20); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill $SP 2>/dev/null
grep -E 'Traceback|\[Error\]' "$OUT/server.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -6 | cut -c1-240
grep -vE "$SPAM" "$OUT/server.kit.log" > "$OUT/server.log"; rm -f "$OUT/server.kit.log"
ls -la "$OUT" | grep png
