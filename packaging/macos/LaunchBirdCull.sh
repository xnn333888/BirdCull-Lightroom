#!/bin/bash
set -euo pipefail

if [[ "$(uname -s)" != Darwin || "$EUID" == 0 ]]; then
    echo "请在 Mac 上以普通登录用户运行 BirdCull。"
    exit 1
fi

app_dir="${1:-}"
script_dir="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "$app_dir" ]]; then
    app_dir="$(cd "$script_dir/../../.." && pwd)"
fi
app_dir="${app_dir%/}"

case "$app_dir" in
    /Volumes/*|*/AppTranslocation/*)
        echo "请先将 BirdCull.app 拖入「应用程序（Applications）」文件夹，再从「应用程序」中双击打开。"
        exit 1
        ;;
esac

data_dir="$HOME/Library/Application Support/BirdCull"
mkdir -p "$data_dir/logs"
exec > >(tee -a "$data_dir/logs/install.log") 2>&1
trap 'echo "启动或初始化失败。日志位于：$data_dir/logs/install.log"' ERR

if [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" == 1 && "$(uname -m)" != arm64 ]]; then
    echo "请关闭 Rosetta 模式后再运行 BirdCull。"
    exit 1
fi

export BIRDCULL_DATA_DIR="$data_dir"
payload="$app_dir/Contents/Resources/payload"
python_bin="$payload/python/bin/python3"

if [[ ! -x "$python_bin" ]]; then
    echo "应用包内的 Python 运行环境缺失：$python_bin"
    exit 1
fi

# Verify/copy only the standard model files (~215 MB) and keep Python inside BirdCull.app.
python_bin="$("$python_bin" -I "$payload/offline_payload.py" --in-place-runtime)"

launcher="$data_dir/OpenBirdCull"
install -m 755 "$script_dir/OpenBirdCull" "$launcher"

# Install or update Lightroom Classic plugin only when missing or changed.
modules="$HOME/Library/Application Support/Adobe/Lightroom/Modules"
plugin="$modules/BirdCull.lrplugin"
src_plugin="$payload/plugin/BirdCull.lrplugin"
plugin_changed=0
if [[ ! -d "$plugin" ]] || ! diff -rq "$src_plugin" "$plugin" >/dev/null 2>&1; then
    mkdir -p "$modules"
    staged="$(mktemp -d "$modules/.birdcull.XXXXXX")"
    ditto "$src_plugin" "$staged/BirdCull.lrplugin"
    if [[ -e "$plugin" || -L "$plugin" ]]; then
        backups="$data_dir/plugin-backups"
        mkdir -p "$backups"
        backup="$(mktemp -d "$backups/plugin.XXXXXX")"
        mv "$plugin" "$backup/"
    fi
    mv "$staged/BirdCull.lrplugin" "$plugin"
    rmdir "$staged"
    plugin_changed=1
fi

# Configure LaunchAgent pointing directly to the bundled Python inside BirdCull.app.
agent="$HOME/Library/LaunchAgents/com.birdcull.server.plist"
mkdir -p "$HOME/Library/LaunchAgents"
plist_changed="$("$python_bin" -I - "$agent" "$data_dir" "$python_bin" <<'PY'
import plistlib
import sys
from pathlib import Path

agent_path, data_dir, python = sys.argv[1:]
agent = Path(agent_path)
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
new_bytes = plistlib.dumps(config)
if agent.is_file() and agent.read_bytes() == new_bytes:
    print("0")
else:
    staged = Path(agent_path + ".tmp")
    staged.write_bytes(new_bytes)
    staged.replace(agent)
    print("1")
PY
)"

domain="gui/$(id -u)"
if [[ "$plist_changed" == "1" ]] || ! launchctl print "$domain/com.birdcull.server" >/dev/null 2>&1; then
    launchctl bootout "$domain/com.birdcull.server" 2>/dev/null || true
    launchctl bootstrap "$domain" "$agent" 2>/dev/null || true
fi

"$launcher" --check-only
if [[ "$plugin_changed" == "1" ]]; then
    echo "BIRDCULL_FIRST_SETUP=1"
fi
