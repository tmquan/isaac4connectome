#!/usr/bin/env bash
# Run from your Mac (uses the Host aliases in ~/.ssh/config).
# Writes probes/<host>.txt in the repo so Claude can read them.
# Usage: bash scripts/run_probes.sh [probe|probe2]
set -u
cd "$(dirname "$0")/.."
P="${1:-probe}"
mkdir -p probes
for h in pmgb300ws-0236 fractal-ts2-099; do
  echo ">> $P on $h"
  ssh -o ConnectTimeout=15 "$h" 'bash -s' < "scripts/$P.sh" > "probes/$h.$P.txt" 2>&1 \
    && echo "   ok -> probes/$h.$P.txt" || echo "   FAILED (see probes/$h.$P.txt)"
done
