#!/usr/bin/env bash
# Run once on the Mac: creates/updates conda env "i4c", then runs probe2 on both servers.
set -eu
cd "$(dirname "$0")/.."
command -v conda >/dev/null || { echo "conda not found on PATH"; exit 1; }
if conda env list | awk '{print $1}' | grep -qx i4c; then
  conda env update -n i4c -f environment.mac.yml --prune
else
  conda env create -f environment.mac.yml
fi
conda run -n i4c python -c "import sys, h5py, numpy, mcp; print('i4c env OK: python', sys.version.split()[0])"
# usd-core may not have a Python 3.14 wheel yet; optional on the Mac (USD authoring happens on the servers).
conda run -n i4c pip install -q usd-core && conda run -n i4c python -c "from pxr import Usd; print('usd', Usd.GetVersion())" \
  || echo "NOTE: usd-core not installable on this Python; skipping (not needed locally)"
bash scripts/remote.sh all scripts/probe2.sh
echo "Done. Tell Claude: logs are in logs/"
