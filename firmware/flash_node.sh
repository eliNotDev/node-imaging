#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ENV_NAME="freenove_s3_n16r8"

usage() {
  cat <<'EOF'
Usage:
  USB flash (sets & persists node_id in NVS):
    ./flash_node.sh <node_id 0..4> <serial_port>
    Example: ./flash_node.sh 0 /dev/ttyACM0

  Wi-Fi OTA update (preserves existing NVS node_id):
    ./flash_node.sh --ota <node_ip>
    Example: ./flash_node.sh --ota 192.168.1.42
EOF
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

if ! command -v pio >/dev/null 2>&1; then
  echo "Error: PlatformIO CLI ('pio') not found." >&2
  echo "Install it with: uv tool install platformio" >&2
  exit 1
fi

if [[ "$1" == "--ota" ]]; then
  NODE_IP="$2"
  echo "Building $ENV_NAME for OTA (preserving NVS node_id)..."
  pio run -e "$ENV_NAME"
  BIN="$SCRIPT_DIR/.pio/build/$ENV_NAME/firmware.bin"
  if [[ ! -f "$BIN" ]]; then
    echo "Error: firmware binary not found at $BIN" >&2
    exit 1
  fi
  echo "Uploading $BIN -> http://$NODE_IP:8081/ota ..."
  curl -fsS --data-binary "@$BIN" "http://$NODE_IP:8081/ota"
  echo ""
  echo "Done. Check status: curl http://$NODE_IP:8081/status"
  exit 0
fi

NODE_ID="$1"
PORT="$2"

if ! [[ "$NODE_ID" =~ ^[0-4]$ ]]; then
  echo "Error: node_id must be 0..4 (got '$NODE_ID')" >&2
  exit 1
fi

if [[ ! -f "$SCRIPT_DIR/src/node_config.h" ]]; then
  echo "Warning: src/node_config.h not found. Copy src/node_config.example.h and set WIFI_SSID/WIFI_PASS first." >&2
  exit 1
fi

echo "Flashing node_id=$NODE_ID ($ENV_NAME) to $PORT ..."
PLATFORMIO_BUILD_FLAGS="-DNODE_ID=$NODE_ID -DNODE_ID_EXPLICIT=1" \
  pio run -e "$ENV_NAME" -t upload --upload-port "$PORT"
echo "Done. Serial monitor: pio device monitor -p $PORT -b 115200"
