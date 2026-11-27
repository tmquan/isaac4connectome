#!/usr/bin/env bash
# Headless RTX smoke render in the i4c env, over several anti-aliasing / renderer configs
# (DLSS cannot initialise on the GB300 aarch64 stack, so we look for a config that renders without it).
# Full Kit logs: out/smoke/<tag>.kit.log
OUT="$HOME/isaac4connectome/out/smoke"
mkdir -p "$OUT"; rm -f "$OUT"/*.json "$OUT"/*.png
source "$HOME/isaac4connectome/scripts/activate.sh" || exit 1
echo "python: $(which python)"
python - <<'EOF'
import importlib, importlib.metadata as md
for m, d in {"isaacsim":"isaacsim","numpy":"numpy","h5py":"h5py","zarr":"zarr","cc3d":"connected-components-3d","fastremap":"fastremap",
             "zmesh":"zmesh","kimimaro":"kimimaro","mcp":"mcp","warp":"warp-lang","cloudvolume":"cloud-volume","caveclient":"caveclient","torch":"torch"}.items():
    try: importlib.import_module(m); print(f"  ok   {d} {md.version(d)}")
    except Exception as e: print(f"  FAIL {d} {type(e).__name__}: {str(e)[:80]}")
EOF
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender'
for cfg in "taa 1 RaytracedLighting" "noaa 0 RaytracedLighting" "fxaa 2 RaytracedLighting" "pt 0 PathTracing"; do
  set -- $cfg; tag=$1
  echo; echo "=== config $tag (aa=$2 renderer=$3) ==="
  timeout 240 python smoke/isaac_smoke.py --out "$OUT" --tag "$tag" --aa "$2" --renderer "$3" --frames 30 > "$OUT/$tag.kit.log" 2>&1
  echo "exit=$?  dlss-error lines: $(grep -cE "$SPAM" "$OUT/$tag.kit.log")"
  grep -E '^\[i4c\] (kit|RESULT)|Traceback' "$OUT/$tag.kit.log"
  grep -E '\[Error\]' "$OUT/$tag.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -8
done
echo; ls -la "$OUT"
