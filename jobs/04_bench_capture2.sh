#!/usr/bin/env bash
# Round 2: which capture path actually refreshes the image, and cheaper/cleaner render settings.
OUT="$HOME/isaac4connectome/out/bench2"
mkdir -p "$OUT"; rm -f "$OUT"/*
source "$HOME/isaac4connectome/scripts/activate.sh" || exit 1
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
DLD="--/rtx-transient/dldenoiser/enabled=false --/rtx/newDenoiser/enabled=false --/rtx/post/dlssrr/enabled=false"
run() { tag=$1; shift
  timeout 300 python smoke/bench_capture.py --out "$OUT" --tag "$tag" "$@" > "$OUT/$tag.kit.log" 2>&1; rc=$?
  echo "== $tag exit=$rc"
  grep -E '^\[i4c\] RESULT' "$OUT/$tag.kit.log" | python -c 'import sys,json
l=sys.stdin.read().strip()
d=json.loads(l.split("RESULT",1)[1]) if l else {}
for k in ("update_ms","update_readback_ms","play_update_readback_ms","move_update","move_step_rt1","move_play","step_rt1_ms","rendermode","error"):
    if k in d: print("   %-24s %s" % (k, str(d[k])[:300]))'
  grep -E 'Traceback|\[Error\]' "$OUT/$tag.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -3 | cut -c1-200
  grep -vE "$SPAM" "$OUT/$tag.kit.log" > "$OUT/$tag.log"; rm -f "$OUT/$tag.kit.log"
}
run rt_base     --renderer RaytracedLighting $DLD
run rt_optix    --renderer RaytracedLighting $DLD --/rtx/realtime/optixDenoiser/enabled=true
run rt_optix_b1 --renderer RaytracedLighting $DLD --/rtx/realtime/optixDenoiser/enabled=true --/rtx/rtpt/maxBounces=1 --/rtx/rtpt/cached/enabled=false
run rt_nolimit  --renderer RaytracedLighting $DLD --/app/runLoops/main/rateLimitEnabled=false --/app/vsync=false
run pt_spp1     --renderer PathTracing --spp 1 --/app/runLoops/main/rateLimitEnabled=false --/app/vsync=false
