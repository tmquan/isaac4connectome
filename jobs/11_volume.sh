#!/usr/bin/env bash
# Volume rendering: (1) Warp GPU ray marcher on EM + segmentation, (2) probe native RTX/IndeX NanoVDB volumes.
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
OUT="$HOME/isaac4connectome/out/volren"; mkdir -p "$OUT"; rm -rf "$OUT"/*
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "=== 1. Warp volume renderer (standalone) ==="
for sc in cremi3d_A snemi3d_AC4 microns_105000_80000_16500; do
  [ -f "$I4C_CACHE/$sc/em.npy" ] || { echo "$sc: no em.npy in cache (re-ingest needed) - skipped"; continue; }
  timeout 600 python samples/volren_test.py --scene "$I4C_CACHE/$sc" --out "$OUT" 2>&1 | grep -vE '^Warp |^   |CUDA Toolkit|Devices:|Kernel cache|^Module ' | tail -30
done
echo; echo "=== 2. native RTX volume probe ==="
for cfg in "RaytracedLighting" "PathTracing"; do
  I4C_RENDERER=$cfg timeout 300 python smoke/probe_volume.py "$OUT/native" > "$OUT/probe_$cfg.kit.log" 2>&1; echo "-- $cfg exit=$?"
  grep -E '^\[i4c\]|Traceback' "$OUT/probe_$cfg.kit.log" | cut -c1-420
  grep -E '\[Error\]' "$OUT/probe_$cfg.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -6 | cut -c1-220
  grep -vE "$SPAM" "$OUT/probe_$cfg.kit.log" > "$OUT/probe_$cfg.log"; rm -f "$OUT/probe_$cfg.kit.log"
done
rm -f "$OUT/native/blob.nvdb"
ls "$OUT" "$OUT/native" 2>/dev/null | head -60
