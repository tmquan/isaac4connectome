#!/usr/bin/env bash
# Run on the Mac: opens an SSH tunnel to the render server on the GB300 and starts the MCP server over stdio.
# Point an MCP client at this script as its command. Needs the local conda env i4c (has `mcp`).
cd "$(dirname "$0")/.."
PORT="${I4C_PORT:-8765}"
if ! curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
  ssh -f -N -o ExitOnForwardFailure=yes -L "$PORT:127.0.0.1:8765" pmgb300ws-0236 || { echo "tunnel failed" >&2; exit 1; }
  sleep 1
fi
export I4C_URL="http://127.0.0.1:$PORT"
exec conda run --no-capture-output -n i4c python -m i4c.mcp_server "$@"
