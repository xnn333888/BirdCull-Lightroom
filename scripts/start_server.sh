#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$PROJECT_DIR/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1

if [ ! -x "$PROJECT_DIR/.venv/bin/birdcull" ]; then
    echo "Error: Python virtualenv not found. Please run scripts/install_env.sh first." >&2
    exit 1
fi

HOST="${BIRDCULL_HOST:-127.0.0.1}"
PORT="${BIRDCULL_PORT:-8765}"
echo ">>> Starting BirdCull local AI server at http://${HOST}:${PORT} ..."
exec "$PROJECT_DIR/.venv/bin/birdcull" serve --host "$HOST" --port "$PORT"
