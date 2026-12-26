#!/usr/bin/env bash
set -euo pipefail

# edu-avatar one-command local launcher
# Usage:
#   ./start.sh                  # local only (http://127.0.0.1:8090)
#   ./start.sh --host 0.0.0.0   # bind all interfaces for LAN / remote access
#   ./start.sh --share          # also expose browser port via Cloudflare Quick Tunnel
#   ./start.sh --with-nokey     # also start Vist233/nokey free LLM endpoint on :4141

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="127.0.0.1"
PORT="8090"
SHARE=0
WITH_NOKEY=0
OFFLINE_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --share) SHARE=1; HOST="0.0.0.0"; shift ;;
    --with-nokey) WITH_NOKEY=1; shift ;;
    --offline) OFFLINE_FLAG="--offline"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

if [[ "$WITH_NOKEY" -eq 1 ]]; then
  if command -v npx >/dev/null 2>&1; then
    echo "[edu-avatar] Starting Vist233/nokey on http://127.0.0.1:4141 ..."
    npx -y github:Vist233/nokey >/tmp/edu-avatar-nokey.log 2>&1 &
    PIDS+=($!)
    sleep 2
  else
    echo "[edu-avatar] Warning: npx not found; skipping nokey (will fall back to DEEPSEEK_API_KEY or offline KB)."
  fi
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x "$HOME/.pyenv/versions/Agent/bin/python" ]]; then
  PYTHON_BIN="$HOME/.pyenv/versions/Agent/bin/python"
fi

echo "[edu-avatar] Starting Web UI & API on http://${HOST}:${PORT} ..."
PYTHONPATH="${ROOT_DIR}/src" "$PYTHON_BIN" -m edu_qa.server --host "$HOST" --port "$PORT" $OFFLINE_FLAG &
SERVER_PID=$!
PIDS+=($SERVER_PID)
sleep 1

if [[ "$SHARE" -eq 1 ]]; then
  if command -v cloudflared >/dev/null 2>&1; then
    echo "[edu-avatar] Exposing browser port ${PORT} via Cloudflare Quick Tunnel ..."
    cloudflared tunnel --url "http://127.0.0.1:${PORT}" &
    PIDS+=($!)
  else
    echo "[edu-avatar] cloudflared not found. Server is bound to ${HOST}:${PORT}; expose port ${PORT} with your reverse proxy or install cloudflared."
  fi
fi

wait "$SERVER_PID"
