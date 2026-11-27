#!/usr/bin/env bash
# Sync this repo to a server, run a job there, pull logs + small outputs back.
# Usage: bash scripts/remote.sh <render|data|all|host> <path/to/job.sh> [args...]
# Remote layout: ~/isaac4connectome (code), ~/isaac4connectome/out (results)
# Local results: logs/<host>.<job>.log and out/<host>/...
set -u
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { echo "usage: $0 <render|data|all|host> <job.sh> [args...]"; exit 2; }
target="$1"; job="$2"; shift 2
case "$target" in
  render) hosts="pmgb300ws-0236" ;;
  data)   hosts="fractal-ts2-099" ;;
  all)    hosts="pmgb300ws-0236 fractal-ts2-099" ;;
  *)      hosts="$target" ;;
esac
[ -f "$job" ] || { echo "no such job: $job"; exit 2; }
mkdir -p logs
name="$(basename "$job" .sh)"
args=""; for a in "$@"; do args="$args $(printf '%q' "$a")"; done
rc=0
for h in $hosts; do
  log="logs/$h.$name.log"
  echo ">> $name on $h  (log: $log)"
  rsync -az --exclude .git --exclude logs --exclude probes --exclude out --exclude '__pycache__' \
        ./ "$h:isaac4connectome/" || { echo "rsync to $h failed"; rc=1; continue; }
  { echo "# $(date -u +%FT%TZ) host=$h job=$job args=$*"
    ssh -o ConnectTimeout=15 -o ServerAliveInterval=30 "$h" "cd ~/isaac4connectome && bash $job$args"
    echo "# exit=$?"; } 2>&1 | tee "$log"
  grep -q '^# exit=0$' "$log" || rc=1
  mkdir -p "out/$h"
  rsync -az --max-size=30m "$h:isaac4connectome/out/" "out/$h/" 2>/dev/null || true
done
exit $rc
