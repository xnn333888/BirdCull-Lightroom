#!/bin/bash
set -euo pipefail

if [[ "$(uname -s)" != Darwin || "$EUID" == 0 ]]; then
    echo "请在 Mac 上以普通登录用户运行此安装程序。"
    exit 1
fi

source_dir="$(cd "$(dirname "$0")" && pwd)"
data_dir="$HOME/Library/Application Support/BirdCull"
mkdir -p "$data_dir/logs"
exec > >(tee -a "$data_dir/logs/install.log") 2>&1
trap 'echo "安装失败。日志位于：$data_dir/logs/install.log"' ERR

if [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" == 1 && "$(uname -m)" != arm64 ]]; then
    echo "请关闭 Terminal 的「使用 Rosetta 打开」选项，再运行安装程序。"
    exit 1
fi

export BIRDCULL_DATA_DIR="$data_dir"
export UV_PYTHON_INSTALL_DIR="$data_dir/tools/python"
export UV_CACHE_DIR="$data_dir/cache/uv"
export UV_PYTHON_PREFERENCE=only-managed
export UV_LINK_MODE=copy
uv_bin="$data_dir/tools/bin/uv"
if [[ ! -x "$uv_bin" ]]; then
    uv_installer="$(mktemp)"
    curl -fsSL --retry 3 -o "$uv_installer" https://astral.sh/uv/0.9.26/install.sh
    env UV_INSTALL_DIR="$data_dir/tools/bin" UV_NO_MODIFY_PATH=1 /bin/sh "$uv_installer"
    rm -f "$uv_installer"
fi

echo "正在安装 BirdCull 运行环境和筛片模型，首次安装需要联网。"
python_version=3.12
if [[ "$(uname -m)" == x86_64 ]]; then
    python_version=3.11
fi
runtime_dir="$data_dir/runtime"
if [[ ! -x "$runtime_dir/bin/python" ]]; then
    "$uv_bin" venv --python "$python_version" "$runtime_dir"
fi
python_bin="$runtime_dir/bin/python"
"$uv_bin" pip install --only-binary ':all:' --python "$python_bin" "$source_dir/payload/"birdcull-*.whl
"$python_bin" -m birdcull.cli download-models --vlm none --require-standard

launcher="$data_dir/OpenBirdCull"
install -m 755 "$source_dir/OpenBirdCull" "$launcher"
agent="$HOME/Library/LaunchAgents/com.birdcull.server.plist"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Applications"
"$python_bin" - "$agent" "$data_dir" "$python_bin" <<'PY'
import plistlib
import sys
from pathlib import Path

agent, data_dir, python = sys.argv[1:]
root = Path(data_dir)
config = {
    "Label": "com.birdcull.server",
    "ProgramArguments": [python, "-m", "birdcull.cli", "serve"],
    "WorkingDirectory": data_dir,
    "EnvironmentVariables": {"BIRDCULL_DATA_DIR": data_dir},
    "RunAtLoad": True,
    "StandardOutPath": str(root / "logs" / "server.out.log"),
    "StandardErrorPath": str(root / "logs" / "server.err.log"),
}
staged = Path(agent + ".tmp")
staged.write_bytes(plistlib.dumps(config))
staged.replace(agent)
PY

# A previous source installation uses the same LaunchAgent label.
domain="gui/$(id -u)"
launchctl bootout "$domain/com.birdcull.server" 2>/dev/null || true
launchctl bootstrap "$domain" "$agent"
"$launcher" --check-only

modules="$HOME/Library/Application Support/Adobe/Lightroom/Modules"
plugin="$modules/BirdCull.lrplugin"
mkdir -p "$modules"
staged="$(mktemp -d "$modules/.birdcull.XXXXXX")"
ditto "$source_dir/payload/plugin/BirdCull.lrplugin" "$staged/BirdCull.lrplugin"
if [[ -e "$plugin" || -L "$plugin" ]]; then
    backups="$data_dir/plugin-backups"
    mkdir -p "$backups"
    backup="$(mktemp -d "$backups/plugin.XXXXXX")"
    mv "$plugin" "$backup/"
fi
mv "$staged/BirdCull.lrplugin" "$plugin"
rmdir "$staged"

# Compile the Finder launcher with macOS's own AppleScript tools.
app_stage="$(mktemp -d "$HOME/Applications/.birdcull.XXXXXX")"
osacompile -o "$app_stage/BirdCull.app" "$source_dir/BirdCull.applescript"
app="$HOME/Applications/BirdCull.app"
if [[ -e "$app" || -L "$app" ]]; then
    mkdir -p "$data_dir/app-backups"
    backup="$(mktemp -d "$data_dir/app-backups/app.XXXXXX")"
    mv "$app" "$backup/"
fi
mv "$app_stage/BirdCull.app" "$app"
rmdir "$app_stage"
echo "BirdCull 安装完成。重启 Lightroom Classic 后，从「图库 > 增效工具额外功能」打开 BirdCull。"
open "$app"
