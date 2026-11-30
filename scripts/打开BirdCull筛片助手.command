#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
URL="http://127.0.0.1:8765/"

# If server is already running, just open the browser UI
if curl -fsS "http://127.0.0.1:8765/health" >/dev/null 2>&1; then
    open "$URL"
    exit 0
fi

# Open browser after server starts
(
    for _ in $(seq 1 30); do
        if curl -fsS "http://127.0.0.1:8765/health" >/dev/null 2>&1; then
            open "$URL"
            break
        fi
        sleep 0.5
    done
) &

cd "$PROJECT_DIR"
exec ./scripts/start_server.sh
