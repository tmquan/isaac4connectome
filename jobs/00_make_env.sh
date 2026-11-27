#!/usr/bin/env bash
# Create a fresh conda env "i4c" on this server. Existing envs (env_isaacsim, viscos, ...) are not touched.
# Usage: bash jobs/00_make_env.sh [isaac] [replace]
#   isaac   : also install Isaac Sim 6.2.0 (pip, ~20 GB) - use on the render host
#   replace : delete an existing i4c env first
WITH_ISAAC=0; REPLACE=0
for a in "$@"; do case "$a" in isaac) WITH_ISAAC=1 ;; replace) REPLACE=1 ;; esac; done
sec() { printf '\n===== %s =====\n' "$1"; }
CONDA=""
for c in "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3" /opt/conda; do [ -x "$c/bin/conda" ] && CONDA="$c" && break; done
[ -n "$CONDA" ] || { echo "conda not found"; exit 1; }
. "$CONDA/etc/profile.d/conda.sh"

sec "CREATE ENV ($(hostname), $(uname -m), isaac=$WITH_ISAAC)"
if conda env list | awk '{print $1}' | grep -qx i4c; then
  if [ "$REPLACE" = 1 ]; then conda env remove -y -n i4c; else echo "i4c already exists (pass 'replace' to rebuild) - reusing"; fi
fi
conda env list | awk '{print $1}' | grep -qx i4c || \
  CONDA_OVERRIDE_CUDA= conda create -y -n i4c --override-channels -c conda-forge python=3.12 pip || exit 1
conda activate i4c || exit 1
PY="$(which python)"; echo "python: $PY ($(python --version 2>&1))"
df -h "$CONDA" | tail -1

if [ "$WITH_ISAAC" = 1 ]; then
  sec "ISAAC SIM 6.2.0 (pip)"
  t=$(date +%s)
  python -m pip install -q "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com || { echo "ISAAC INSTALL FAILED"; exit 1; }
  echo "isaacsim installed in $(( $(date +%s) - t )) s"
fi

sec "DATA STACK"
# never let extras move the versions Isaac Sim pinned
python -m pip freeze 2>/dev/null | grep -iE '^(numpy|scipy|torch|torchvision|pillow|warp-lang|psutil|usd-exchange|trimesh)==' > /tmp/i4c_constraints.txt
echo "constraints:"; cat /tmp/i4c_constraints.txt
FAILED=""
python -m pip install -q -c /tmp/i4c_constraints.txt numpy h5py zarr scikit-image pyyaml tqdm pillow trimesh warp-lang \
  connected-components-3d fastremap zmesh kimimaro mcp || FAILED="$FAILED core"
for p in cloud-volume caveclient usd-core; do
  [ "$p" = usd-core ] && [ "$WITH_ISAAC" = 1 ] && continue   # Isaac Sim ships its own pxr
  python -m pip install -q -c /tmp/i4c_constraints.txt "$p" || FAILED="$FAILED $p"
done
echo "failed groups: ${FAILED:-none}"

sec "VERIFY"
python - <<'EOF'
import importlib, importlib.metadata as md
mods = {"numpy":"numpy","h5py":"h5py","zarr":"zarr","skimage":"scikit-image","cc3d":"connected-components-3d",
        "fastremap":"fastremap","zmesh":"zmesh","kimimaro":"kimimaro","mcp":"mcp","warp":"warp-lang",
        "cloudvolume":"cloud-volume","caveclient":"caveclient","trimesh":"trimesh","torch":"torch","isaacsim":"isaacsim"}
for m, d in mods.items():
    try:
        importlib.import_module(m); v = md.version(d)
        print(f"  ok   {d:28s} {v}")
    except Exception as e:
        print(f"  FAIL {d:28s} {type(e).__name__}: {str(e)[:90]}")
EOF
python -m pip check 2>&1 | head -15
du -sh "$CONDA/envs/i4c" 2>/dev/null
sec "DONE"
