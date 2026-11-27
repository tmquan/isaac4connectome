#!/usr/bin/env bash
# Second read-only probe: Isaac Sim install details, conda envs, HDF5 layout, host-to-host SSH.
DATA_ROOT="${1:-/scratch/EM}"
sec() { printf '\n===== %s =====\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

sec "ARCH"
hostname; uname -m; echo "pagesize=$(getconf PAGESIZE)"
ls /lib/*-linux-gnu/libgomp.so.1 2>/dev/null
dpkg -l 2>/dev/null | grep -E 'python3\.1[0-9]-dev|libvulkan1|libglu1|libxt6|libegl1 ' | awk '{print $2, $3}'
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader 2>/dev/null

sec "CONDA"
CONDA=""
for c in "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3" /opt/conda; do
  [ -x "$c/bin/conda" ] && CONDA="$c" && break
done
echo "conda root: ${CONDA:-none}"
ENVS=""
if [ -n "$CONDA" ]; then
  "$CONDA/bin/conda" --version
  "$CONDA/bin/conda" env list
  ENVS=$("$CONDA/bin/conda" env list | awk 'NF && $1 !~ /^#/ {print $NF}')
  for e in $ENVS; do
    [ -x "$e/bin/python" ] || continue
    hits=$("$e/bin/python" -m pip list 2>/dev/null | grep -iE '^(isaacsim |isaacsim-kernel|isaaclab |usd-core|warp-lang|torch |cupy|cloud-volume|caveclient|h5py|zarr|openvdb|mcp |fastmcp|igneous|zmesh|numpy |scikit-image|trimesh|open3d|cucim|connected-components-3d|fastremap|kimimaro)' | awk '{print $1"="$2}' | tr '\n' ' ')
    echo "[$e] $("$e/bin/python" --version 2>&1) :: $hits"
  done
fi

sec "ISAAC SIM DIRS"
for d in "$HOME"/isaacsim "$HOME"/isaacsim_install "$HOME"/IsaacLab "$HOME"/isaaclab; do
  [ -e "$d" ] || continue
  echo "## $d  ($(du -sh "$d" 2>/dev/null | cut -f1))"
  ls -la "$d" | head -45
  [ -f "$d/VERSION" ] && echo "VERSION: $(cat "$d/VERSION")"
  if [ -d "$d/.git" ]; then
    git -C "$d" remote -v | head -2
    git -C "$d" describe --tags --always 2>/dev/null
    git -C "$d" log -1 --format='%h %ad %s' --date=short
    git -C "$d" status --short | head -10
  fi
  find "$d" -maxdepth 4 \( -name 'isaac-sim.sh' -o -name 'python.sh' -o -name 'isaac-sim.headless*.sh' -o -name 'isaac-sim.streaming.sh' -o -name 'VERSION' \) 2>/dev/null | head -20
  ls -d "$d"/_build/*/* 2>/dev/null
  for v in $(find "$d" -maxdepth 4 -name VERSION 2>/dev/null | head -4); do echo "$v: $(cat "$v")"; done
  ls "$d"/_build/*/release/exts 2>/dev/null | grep -iE 'volume|vdb|replicator|webrtc|livestream|mcp' | head -30
done
ls "$HOME/.cache/ov" "$HOME/.local/share/ov" 2>/dev/null | head
ls "$HOME"/.nvidia-omniverse/logs 2>/dev/null | head -5

sec "HOST-TO-HOST SSH (BatchMode, no prompts)"
for t in local-tranminhq@pmgb300ws-0236.bldgc1.colossus.nvidia.com nvidia@10.84.106.24; do
  ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new "$t" 'echo OK from $(hostname)' 2>&1 | tail -1 | sed "s|^|$t -> |"
done
ls "$HOME/.ssh" 2>/dev/null | grep -vE 'known_hosts'

sec "HDF5 LAYOUT"
if [ -d "$DATA_ROOT" ]; then
  PY=""
  for p in $(for e in $ENVS; do echo "$e/bin/python"; done) "$(command -v python3)"; do
    [ -x "$p" ] && "$p" -c 'import h5py' 2>/dev/null && PY="$p" && break
  done
  echo "python with h5py: ${PY:-NONE}"
  if [ -n "$PY" ]; then
    FILES="$(ls "$DATA_ROOT"/SNEMI3D/*.h5) $(ls "$DATA_ROOT"/CREMI3D/*sample_A*) $(ls "$DATA_ROOT"/MICRONS/*x105000_y80000_z16500*.h5)"
    "$PY" - $FILES <<'EOF'
import sys, h5py
for p in sys.argv[1:]:
    print("##", p)
    try:
        with h5py.File(p, "r") as f:
            if f.attrs: print("  file attrs:", {k: str(v)[:80] for k, v in list(f.attrs.items())[:8]})
            def show(n, o):
                if isinstance(o, h5py.Dataset):
                    a = {k: str(v)[:60] for k, v in list(o.attrs.items())[:6]}
                    print(f"  {n} shape={o.shape} dtype={o.dtype} chunks={o.chunks} comp={o.compression} attrs={a}")
            f.visititems(show)
    except Exception as e:
        print("  ERROR", e)
EOF
  fi
  echo "--- sample norm.json ---"
  for j in "$DATA_ROOT"/SNEMI3D/AC4_em_inputs.h5.norm.json "$DATA_ROOT"/CREMI3D/cremi3d_sample_A_volume.h5.norm.json "$DATA_ROOT"/MICRONS/*x105000_y80000_z16500_volume.h5.norm.json; do
    echo "## $j"; head -c 600 "$j"; echo
  done
else
  echo "$DATA_ROOT not present here"
fi
sec "DONE"
