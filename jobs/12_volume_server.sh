#!/usr/bin/env bash
# Volume renderer through the render server (inside the Isaac Sim process), then a second native-volume probe (OpenVDB).
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
bash jobs/08_agent_demo.sh "${1:-cremi3d,snemi3d}" 1280x720 2>&1 | grep -vE '^mcp |^mcp\.server|introspection' 
OUT="$HOME/isaac4connectome/out/volren2"; mkdir -p "$OUT"; rm -rf "$OUT"/*
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
echo; echo "=== native RTX volume probe (OpenVDB + OmniVolumeDensity material) ==="
for cfg in "RaytracedLighting" "PathTracing"; do
  I4C_RENDERER=$cfg timeout 300 python smoke/probe_volume.py "$OUT" > "$OUT/probe_$cfg.kit.log" 2>&1; echo "-- $cfg exit=$?"
  grep -E '^\[i4c\] (wrote|UsdVol|\+|RESULT|vdb|material)|Traceback' "$OUT/probe_$cfg.kit.log" | cut -c1-300
  grep -E '\[Error\]' "$OUT/probe_$cfg.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -6 | cut -c1-220
  grep -vE "$SPAM" "$OUT/probe_$cfg.kit.log" > "$OUT/probe_$cfg.log"; rm -f "$OUT/probe_$cfg.kit.log"
done
rm -f "$OUT"/blob.*
