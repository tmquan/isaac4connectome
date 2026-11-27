#!/usr/bin/env bash
# True per-frame and camera-move-to-image latency for the working render modes (2000 prims).
OUT="$HOME/isaac4connectome/out/bench"
mkdir -p "$OUT"; rm -f "$OUT"/*
source "$HOME/isaac4connectome/scripts/activate.sh" || exit 1
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
DLD="--/rtx-transient/dldenoiser/enabled=false --/rtx/newDenoiser/enabled=false --/rtx/post/dlssrr/enabled=false"
run() { tag=$1; shift
  timeout 240 python smoke/bench_capture.py --out "$OUT" --tag "$tag" "$@" > "$OUT/$tag.kit.log" 2>&1; rc=$?
  grep -E '^\[i4c\] RESULT' "$OUT/$tag.kit.log" | python -c 'import sys,json
l=sys.stdin.read().strip()
d=json.loads(l.split("RESULT",1)[1]) if l else {}
keys=("ok","update_ms","update_readback_ms","move_to_image_ms","move_frames_needed","step_default_ms","step_rt1_ms","rendermode")
print("   "+"  ".join("%s=%s"%(k,d.get(k)) for k in keys) if d else "   NO RESULT")' | sed "s/^/$(printf '%-16s exit=%s' "$tag" "$rc")/"
  grep -E 'Traceback|\[Error\]' "$OUT/$tag.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -3 | cut -c1-200
  grep -vE "$SPAM" "$OUT/$tag.kit.log" > "$OUT/$tag.log"; rm -f "$OUT/$tag.kit.log"
}
run rt_dldoff      --renderer RaytracedLighting $DLD
run rt_ngxoff      --renderer RaytracedLighting --/ngx/enabled=false
run rt_dldoff_4k   --renderer RaytracedLighting $DLD --res 3840x2160
run pt_spp1        --renderer PathTracing --spp 1
run pt_spp8        --renderer PathTracing --spp 8
ls "$OUT"
