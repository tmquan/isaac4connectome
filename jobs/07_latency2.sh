#!/usr/bin/env bash
# Try to remove the 4-frame capture delay (Isaac Lab's synchronous-rendering flags) and see how frame time scales
# with resolution. Then run the CREMI3D sample if its data has arrived.
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
SCENE="$I4C_CACHE/snemi3d_AC4"; OUT="$HOME/isaac4connectome/out/latency2"
mkdir -p "$OUT"; rm -f "$OUT"/*
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'
LAB="--/app/updateOrder/checkForHydraRenderComplete=1000 --/app/hydraEngine/waitIdle=true --/omni/replicator/asyncRendering=false --/app/asyncRendering=false --/app/asyncRenderingLowLatency=false --/app/runLoops/main/rateLimitEnabled=false --/rtx-transient/dlssg/enabled=false"
run() { tag=$1; shift
  timeout 300 python samples/bench_latency.py --scene "$SCENE" --out "$OUT" --tag "$tag" "$@" > "$OUT/$tag.kit.log" 2>&1; rc=$?
  grep -E '^\[i4c\] RESULT' "$OUT/$tag.kit.log" | python -c 'import sys,json
l=sys.stdin.read().strip()
d=json.loads(l.split("RESULT",1)[1]) if l else {}
if d:
    c=d.get("camera",[{}])[1] if len(d.get("camera",[]))>1 else {}
    h=d.get("hide_395",{})
    print("frame_ms=%-6s camera: delay=%s frames / %s ms   hide395: delay=%s frames / %s ms   diff=%s" % (d.get("frame_ms"), c.get("delay_frames"), c.get("delay_ms"), h.get("delay_frames"), h.get("delay_ms"), c.get("diff",[])[:7]))
    if "error" in d: print(d["error"][-500:])
else: print("NO RESULT")' | sed "s/^/$(printf '%-12s exit=%s  ' "$tag" "$rc")/"
  grep -E 'Traceback|\[Error\]' "$OUT/$tag.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -3 | cut -c1-200
  grep -vE "$SPAM" "$OUT/$tag.kit.log" > "$OUT/$tag.log"; rm -f "$OUT/$tag.kit.log"
}
run base
run lab        $LAB
run lab_check  --/app/updateOrder/checkForHydraRenderComplete=1000
run lab_repl   --/omni/replicator/asyncRendering=false
run r960       --res 960x540
run r640       --res 640x360
run r640_lab   --res 640x360 $LAB

echo; echo "=== CREMI3D sample A ==="
if [ -f "$I4C_DATA/CREMI3D/sample_A_20160501.hdf" ]; then
  bash jobs/05_sample_onprem.sh cremi3d A 2>&1 | grep -vE '^(total|drwx|-rw)' | sed -n '/=== ingest/,$p'
else
  echo "CREMI3D not on this host yet: $(ls "$I4C_DATA" 2>/dev/null | tr '\n' ' ')  -> run scripts/copy_data.sh on the Mac"
fi
