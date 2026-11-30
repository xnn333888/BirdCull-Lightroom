#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="$PROJECT_DIR/.tools"
UV_BIN="$TOOLS_DIR/bin/uv"

mkdir -p "$TOOLS_DIR/bin" "$TOOLS_DIR/python" "$PROJECT_DIR/models" "$PROJECT_DIR/cache/huggingface"

if [ ! -x "$UV_BIN" ]; then
    echo ">>> Installing standalone uv into $TOOLS_DIR/bin ..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$TOOLS_DIR/bin" UV_NO_MODIFY_PATH=1 sh
fi

export UV_PYTHON_INSTALL_DIR="$TOOLS_DIR/python"
export UV_CACHE_DIR="$PROJECT_DIR/cache/uv"

echo ">>> Creating Python 3.12 virtualenv in $PROJECT_DIR/.venv ..."
"$UV_BIN" venv --python 3.12 "$PROJECT_DIR/.venv"

echo ">>> Installing Python dependencies ..."
"$UV_BIN" pip install --python "$PROJECT_DIR/.venv/bin/python" -e "$PROJECT_DIR"

echo ">>> Copying yolo11l-seg.pt if available in references ..."
if [ -f "$PROJECT_DIR/references/SuperPicky/models/yolo11l-seg.pt" ] && [ ! -f "$PROJECT_DIR/models/yolo11l-seg.pt" ]; then
    cp "$PROJECT_DIR/references/SuperPicky/models/yolo11l-seg.pt" "$PROJECT_DIR/models/yolo11l-seg.pt"
fi

echo ">>> Environment ready!"
"$PROJECT_DIR/.venv/bin/python" --version
