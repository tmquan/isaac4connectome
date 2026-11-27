#!/usr/bin/env bash
# Find the fastest working render mode on this host.
# Real-time RTX fails because NGX (DLSS ray reconstruction) cannot initialise; path tracing works.
# Unknown "--/key=value" args are forwarded to Kit at startup by SimulationApp.
OUT="$HOME/isaac4connectome/out/modes"
mkdir -p "$OUT"; rm -f "$OUT"/*
source "$HOME/isaac4connectome/scripts/activate.sh" || exit 1
echo "data on this host:"; du -sh "$HOME"/data/EM/* 2>/dev/null || echo "  ~/data/EM not present (copy_data.sh not run yet)"
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
run() { # tag timeout args...
  tag=$1; to=$2; shift 2
  timeout "$to" python smoke/isaac_smoke.py --out "$OUT" --tag "$tag" --frames 20 "$@" > "$OUT/$tag.kit.log" 2>&1
  rc=$?
  r=$(grep -E '^\[i4c\] RESULT' "$OUT/$tag.kit.log" | python -c 'import sys,json
l=sys.stdin.read().strip()
if l:
    d=json.loads(l.split("RESULT",1)[1]); print("ok=%s frame_ms=%s first_frame_s=%s mode=%s spp=%s ngx=%s" % tuple(d.get(k) for k in ("ok","frame_ms","first_frame_s","rendermode","spp","ngx_enabled")))')
  printf '%-14s exit=%-3s ngx-errors=%-6s %s\n' "$tag" "$rc" "$(grep -cE "$SPAM" "$OUT/$tag.kit.log")" "${r:-NO RESULT}"
  grep -E '\[Error\]|Traceback' "$OUT/$tag.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -4 | cut -c1-220
  # keep the synced logs small
  grep -vE "$SPAM" "$OUT/$tag.kit.log" > "$OUT/$tag.log"; rm -f "$OUT/$tag.kit.log"
}
echo; echo "--- real-time candidates (NGX disabled at startup) ---"
run rt_ngxoff     80 --aa 0 --renderer RaytracedLighting --/ngx/enabled=false
run rt_ngxoff_taa 80 --aa 1 --renderer RaytracedLighting --/ngx/enabled=false
run rt_dldoff     80 --aa 0 --renderer RaytracedLighting --/rtx-transient/dldenoiser/enabled=false --/rtx/newDenoiser/enabled=false --/rtx/post/dlssrr/enabled=false
run rtpt_ngxoff   80 --aa 0 --renderer RaytracedLighting --rendermode RealTimePathTracing --/ngx/enabled=false
echo; echo "--- path tracing, samples-per-frame sweep ---"
for s in 1 4 16 64; do run pt_spp$s 120 --aa 0 --renderer PathTracing --spp $s; done
echo; ls -la "$OUT" | grep -E 'png|json' 
