#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_PLUGIN="$PROJECT_DIR/plugin/BirdCull.lrplugin"
LR_MODULES_DIR="$HOME/Library/Application Support/Adobe/Lightroom/Modules"
DEST_PLUGIN="$LR_MODULES_DIR/BirdCull.lrplugin"

mkdir -p "$LR_MODULES_DIR"
rm -rf "$DEST_PLUGIN"
ln -s "$SRC_PLUGIN" "$DEST_PLUGIN"

echo ">>> Linked Lightroom Classic plugin:"
echo "    $DEST_PLUGIN -> $SRC_PLUGIN"
echo ">>> Restart Lightroom Classic (or open File -> Plug-in Manager to verify 'BirdCull 鸟类智能筛片')."
