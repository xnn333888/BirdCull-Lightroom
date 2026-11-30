#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGENTS_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$AGENTS_DIR/com.birdcull.server.plist"
LOG_OUT="$PROJECT_DIR/cache/server.out.log"
LOG_ERR="$PROJECT_DIR/cache/server.err.log"

mkdir -p "$AGENTS_DIR" "$PROJECT_DIR/cache"

cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.birdcull.server</string>

    <key>ProgramArguments</key>
    <array>
        <string>$PROJECT_DIR/.venv/bin/birdcull</string>
        <string>serve</string>
        <string>--host</string>
        <string>127.0.0.1</string>
        <string>--port</string>
        <string>8765</string>
    </array>

    <key>WorkingDirectory</key>
    <string>$PROJECT_DIR</string>

    <key>EnvironmentVariables</key>
    <dict>
        <key>HF_HOME</key>
        <string>$PROJECT_DIR/cache/huggingface</string>
        <key>YOLO_CONFIG_DIR</key>
        <string>$PROJECT_DIR/cache/ultralytics</string>
        <key>HF_HUB_DISABLE_TELEMETRY</key>
        <string>1</string>
    </dict>

    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>

    <key>StandardOutPath</key>
    <string>$LOG_OUT</string>
    <key>StandardErrorPath</key>
    <string>$LOG_ERR</string>
</dict>
</plist>
EOF

# Unload existing agent and stop any stale manual birdcull server holding port 8765
launchctl bootout "gui/$(id -u)" "$PLIST_PATH" >/dev/null 2>&1 || true
pkill -f "birdcull serve" >/dev/null 2>&1 || true
sleep 0.5
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
launchctl kickstart -k "gui/$(id -u)/com.birdcull.server"

# Wait briefly for health endpoint
for _ in $(seq 1 20); do
    if curl -fsS http://127.0.0.1:8765/health >/dev/null 2>&1; then
        echo ">>> BirdCull background auto-start installed and running!"
        curl -fsS http://127.0.0.1:8765/health
        echo ""
        exit 0
    fi
    sleep 0.5
done

echo ">>> LaunchAgent loaded, check logs at $LOG_ERR if not yet responding." >&2
exit 1
