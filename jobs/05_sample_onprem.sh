#!/usr/bin/env bash
# On-prem sample: ingest (mesh + USD + EM slices) and render with Isaac Sim.
# Usage: bash jobs/05_sample_onprem.sh [dataset] [name]     default: snemi3d AC4
DS="${1:-snemi3d}"; NAME="${2:-AC4}"
cd "$HOME/isaac4connectome"
source scripts/activate.sh || exit 1
SCENE="$I4C_CACHE/${DS}_${NAME}"; OUT="$HOME/isaac4connectome/out/${DS}_${NAME}"
mkdir -p "$OUT" "$I4C_CACHE"; rm -f "$OUT"/*
echo "data root: $I4C_DATA"; du -sh "$I4C_DATA"/* 2>/dev/null; ls -la "$I4C_DATA"/SNEMI3D "$I4C_DATA"/CREMI3D 2>/dev/null | head -40
python -c "import zmesh, inspect; print('zmesh.Mesher.get', inspect.signature(zmesh.Mesher.get))" 2>&1 | tail -1
SPAM='NGX CreateFeature|Failed to create feature|DLSS RenderOp|multiTickRateRender|Rendering failed'

echo; echo "=== ingest $DS $NAME ==="
python -m i4c.ingest "$DS" "$NAME" > "$OUT/ingest.log" 2>&1; rc=$?
grep -E '^\[i4c\]|Traceback|Error' "$OUT/ingest.log" | cut -c1-400
[ "$rc" = 0 ] || { echo "ingest exit=$rc"; tail -30 "$OUT/ingest.log"; exit 1; }
ls -la "$SCENE" "$SCENE/slices"

echo; echo "=== render ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
timeout 600 python samples/render_sample.py --scene "$SCENE" --out "$OUT" > "$OUT/render.kit.log" 2>&1; rc=$?
echo "render exit=$rc"
grep -E '^\[i4c\] RESULT' "$OUT/render.kit.log" | python -c 'import sys,json
l=sys.stdin.read().strip()
d=json.loads(l.split("RESULT",1)[1]) if l else {}
[print("   %-20s %s" % (k, str(v)[:1500])) for k,v in d.items()]'
grep -E 'Traceback|\[Error\]' "$OUT/render.kit.log" | grep -vE "$SPAM" | sed -E 's/^[0-9TZ:-]+ \[[0-9,]+ms\] //' | sort | uniq -c | sort -rn | head -8 | cut -c1-240
grep -vE "$SPAM" "$OUT/render.kit.log" > "$OUT/render.log"; rm -f "$OUT/render.kit.log"
ls -la "$OUT"
