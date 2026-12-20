#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="/tmp/opencode"
mkdir -p "$LOG_DIR"
cd "$ROOT"

while true; do
  if ! pgrep -f 'python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000' >/dev/null; then
    setsid -f bash -c "cd '$ROOT' && exec python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 >> '$LOG_DIR/uvicorn.log' 2>&1"
    sleep 2
  fi

  if ! pgrep -f 'cloudflared tunnel --url http://127.0.0.1:8000' >/dev/null; then
    mv "$LOG_DIR/cloudflared.log" "$LOG_DIR/cloudflared.prev.log" 2>/dev/null || true
    setsid -f bash -c "exec '$ROOT/bin/cloudflared' tunnel --url http://127.0.0.1:8000 --no-autoupdate > '$LOG_DIR/cloudflared.log' 2>&1"
    sleep 10
  fi

  url="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG_DIR/cloudflared.log" 2>/dev/null | head -1 || true)"
  if [ -n "$url" ]; then
    printf '%s\n' "$url" > "$ROOT/LIVE_URL.txt"
  fi

  sleep 20
done
