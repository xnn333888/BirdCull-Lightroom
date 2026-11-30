#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$PROJECT_DIR/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1

VLM_ARG="${1:-7b}"
exec "$PROJECT_DIR/.venv/bin/birdcull" download-models --vlm "$VLM_ARG"
