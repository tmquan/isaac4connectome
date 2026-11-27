#!/usr/bin/env bash
# Read-only environment probe. Changes nothing on the machine.
# Usage: bash probe.sh [DATA_ROOT]   (default /scratch/EM)
DATA_ROOT="${1:-/scratch/EM}"
sec() { printf '\n===== %s =====\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

sec "HOST"
hostname -f 2>/dev/null || hostname
date -u
whoami
(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")
uname -r
ldd --version 2>&1 | head -1

sec "CPU / RAM"
lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|Socket|Thread'
free -g 2>/dev/null | head -2

sec "DISK"
df -hT / "$HOME" /scratch /tmp 2>/dev/null
mount 2>/dev/null | grep -E 'nfs|lustre|cifs|fuse' | head -20

sec "GPU"
if have nvidia-smi; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
  nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv 2>/dev/null | head -20
else
  echo "nvidia-smi: NOT FOUND"
fi
have vulkaninfo && vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|apiVersion|driverInfo' | head -8
ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>/dev/null
echo "DISPLAY=${DISPLAY:-<unset>}"

sec "CONDA / PYTHON"
for c in conda mamba micromamba; do have $c && echo "$c: $(command -v $c) $($c --version 2>&1 | head -1)"; done
ls -d "$HOME"/miniconda3 "$HOME"/miniforge3 "$HOME"/mambaforge "$HOME"/anaconda3 /opt/conda 2>/dev/null
have conda && conda env list 2>/dev/null
have python3 && python3 --version
have conda && for e in $(conda env list 2>/dev/null | awk 'NF && $1 !~ /^#/ {print $NF}'); do
  [ -x "$e/bin/pip" ] || continue
  hits=$("$e/bin/pip" list 2>/dev/null | grep -iE '^(isaacsim|isaaclab|omni|usd-core|warp-lang|torch|cupy|cloud-volume|caveclient|h5py|zarr|openvdb|mcp|igneous)' | tr '\n' ';')
  [ -n "$hits" ] && echo "[$e] $("$e/bin/python" --version 2>&1): $hits"
done

sec "ISAAC SIM / OMNIVERSE INSTALLS"
ls -d "$HOME"/isaacsim* "$HOME"/isaac-sim* "$HOME"/IsaacLab* "$HOME"/.local/share/ov/pkg/* /isaac-sim /opt/isaac* /opt/nvidia/isaac* 2>/dev/null
for d in "$HOME"/isaacsim* "$HOME"/isaac-sim* /isaac-sim; do [ -f "$d/VERSION" ] && echo "$d: $(cat "$d/VERSION")"; done
have docker && { docker --version; docker images 2>/dev/null | grep -iE 'isaac|omniverse' | head; }

sec "TOOLS"
for t in git git-lfs tmux screen ffmpeg h5ls gsutil gcloud aws rsync nvcc cmake; do
  have $t && echo "$t: yes" || echo "$t: no"
done

sec "NETWORK EGRESS (5s timeout each)"
for u in https://pypi.org/simple/ https://pypi.nvidia.com/ https://conda.anaconda.org/conda-forge/noarch/repodata.json.zst \
         https://storage.googleapis.com/iarpa_microns/minnie/minnie65/em/info \
         https://global.daf-apis.com/info/ https://github.com/ https://nvcr.io/v2/; do
  code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "$u" 2>/dev/null); echo "${code:-ERR} $u"
done
echo "proxy: http=${http_proxy:+set} https=${https_proxy:+set} (values not printed)"
for h in pmgb300ws-0236.bldgc1.colossus.nvidia.com 10.84.106.24; do
  timeout 4 bash -c "echo > /dev/tcp/$h/22" 2>/dev/null && echo "ssh:22 reachable -> $h" || echo "ssh:22 UNREACHABLE -> $h"
done
ls "$HOME/.cloudvolume/secrets" 2>/dev/null

sec "DATA: $DATA_ROOT"
if [ -d "$DATA_ROOT" ]; then
  du -sh "$DATA_ROOT"/* 2>/dev/null | sort -h | tail -40
  echo "--- tree (depth 4, first 300) ---"
  find "$DATA_ROOT" -maxdepth 4 2>/dev/null | head -300
  echo "--- extension histogram ---"
  find "$DATA_ROOT" -type f 2>/dev/null | sed -E 's/.*\.([A-Za-z0-9]+)$/\1/' | sort | uniq -c | sort -rn | head -20
  echo "--- volume files (first 60, with size) ---"
  find "$DATA_ROOT" -type f \( -iname '*.h5' -o -iname '*.hdf' -o -iname '*.hdf5' -o -iname '*.tif' -o -iname '*.tiff' -o -iname '*.zarr' -o -iname '*.n5' -o -iname '*.npy' -o -iname '*.nrrd' -o -iname 'info' \) -size +1k -printf '%s\t%p\n' 2>/dev/null | head -60
  echo "--- HDF5 structure (first 12 files) ---"
  PY=$(command -v python3)
  for f in $(find "$DATA_ROOT" -type f \( -iname '*.h5' -o -iname '*.hdf' -o -iname '*.hdf5' \) 2>/dev/null | head -12); do
    echo "## $f"
    if have h5ls; then h5ls -r "$f" 2>/dev/null | head -25
    elif "$PY" -c 'import h5py' 2>/dev/null; then
      "$PY" - "$f" <<'EOF'
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    def show(n, o):
        if isinstance(o, h5py.Dataset):
            print(f"  {n} shape={o.shape} dtype={o.dtype} attrs={dict(list(o.attrs.items())[:4])}")
    f.visititems(show)
EOF
    else echo "  (no h5ls / h5py available)"; fi
  done
else
  echo "$DATA_ROOT: NOT PRESENT on this host"
fi

sec "DONE"
