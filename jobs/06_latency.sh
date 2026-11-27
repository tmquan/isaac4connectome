#!/usr/bin/env bash
# Re-ingest SNEMI3D AC4 with parallel meshing, then measure true frames-to-converged-image under several Kit flags.
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
SCENE="$I4C_CACHE/snemi3d_AC4"; OUT="$HOME/isaac4connectome/out/latency"
mkdir -p "$OUT"; rm -f "$OUT"/*
echo "=== ingest (parallel meshing, xy/2) ==="
python -m i4c.ingest snemi3d AC4 2>&1 | grep -E '^\[i4c\]|Traceback|Error' | cut -c1-400
ls -la "$SCENE" | grep usdc
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
run() { tag=$1; shift
  timeout 300 python samples/bench_latency.py --scene "$SCENE" --out "$OUT" --tag "$tag" "$@" > "$OUT/$tag.kit.log" 2>&1; rc=$?
  echo "== $tag exit=$rc  $*"
  grep -E '^\[i4c\] RESULT' "$OUT/$tag.kit.log" | python -c 'import sys,json
l=sys.stdin.read().strip()
d=json.loads(l.split("RESULT",1)[1]) if l else {}
if d:
    print("   frame_ms=%s open_s=%s" % (d.get("frame_ms"), d.get("open_s")))
    for c in d.get("camera", []): print("   camera      frames=%-3s ms=%-7s diff=%s" % (c["frames"], c["ms"], c["diff"]))
    for k in ("hide_395","show_all","hide_slices"):
        c=d.get(k)
        if c: print("   %-11s frames=%-3s ms=%-7s diff=%s" % (k, c["frames"], c["ms"], c["diff"]))
    if "error" in d: print(d["error"][-600:])'
  grep -E 'Traceback|\[Error\]' "$OUT/$tag.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -3 | cut -c1-200
  grep -vE "$SPAM" "$OUT/$tag.kit.log" > "$OUT/$tag.log"; rm -f "$OUT/$tag.kit.log"
}
run base
run sync      --/app/asyncRendering=false --/app/asyncRenderingLowLatency=true
run waitidle  --/app/hydraEngine/waitIdle=true
run sync_wait --/app/asyncRendering=false --/app/asyncRenderingLowLatency=true --/app/hydraEngine/waitIdle=true
run nocache   --/rtx/rtpt/cached/enabled=false --/rtx/rtpt/lightcache/cached/enabled=false
