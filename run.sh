#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT_DIR/.venv/bin/python"

if [[ ! -x "$PY" ]]; then
  echo "Error: virtualenv Python not found at $PY" >&2
  exit 1
fi

SIM_MODE=0
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sim)
      SIM_MODE=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./run.sh [--sim] [receiver_da3.py args...]

Examples:
  ./run.sh                       # Receiver + dashboard only (real ESP32-S3 nodes on UDP :5005)
  ./run.sh --no-undistort        # Pass any receiver_da3.py flag straight through
  ./run.sh --sim                 # Also start 5-node virtual ESP32-S3 simulator
  ./run.sh --sim --process-res 560  # Simulator + receiver at 560px (Balanced)

Press Ctrl+C to cleanly stop all started processes.
EOF
      exit 0
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

SIM_PID=""
RECV_PID=""
CLEANED_UP=0

cleanup() {
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  trap - INT TERM EXIT
  echo ""
  echo "Stopping pipeline..."
  if [[ -n "$RECV_PID" ]] && kill -0 "$RECV_PID" 2>/dev/null; then
    kill -TERM "$RECV_PID" 2>/dev/null || true
    wait "$RECV_PID" 2>/dev/null || true
  fi
  if [[ -n "$SIM_PID" ]] && kill -0 "$SIM_PID" 2>/dev/null; then
    kill -TERM "$SIM_PID" 2>/dev/null || true
    wait "$SIM_PID" 2>/dev/null || true
  fi
}

trap cleanup INT TERM EXIT

if [[ "$SIM_MODE" -eq 1 ]]; then
  echo "Starting 5-node virtual ESP32-S3 UDP streamer (--sim)..."
  "$PY" "$ROOT_DIR/sim/sim_esp32_nodes.py" \
    --mode triggered \
    --preview-fps 12 \
    --stagger-ms 10 \
    --chunk-pace-us 100 \
    --loss 0.0 &
  SIM_PID=$!
  sleep 0.5
else
  echo "Real hardware mode: listening on UDP :5005 (pass --sim to start virtual nodes)."
fi

HAS_TRIG_TARGET=0
for arg in "${PASS_ARGS[@]}"; do
  if [[ "$arg" == "--trigger-target" || "$arg" == --trigger-target=* ]]; then
    HAS_TRIG_TARGET=1
    break
  fi
done

HAS_NO_GT=0
for arg in "${PASS_ARGS[@]}"; do
  if [[ "$arg" == "--no-gt" ]]; then
    HAS_NO_GT=1
    break
  fi
done

TRIG_ARGS=()
if [[ "$HAS_TRIG_TARGET" -eq 0 ]]; then
  if [[ "$SIM_MODE" -eq 1 ]]; then
    TRIG_ARGS+=(--trigger-target 127.0.0.1)
  else
    TRIG_ARGS+=(--trigger-target 255.255.255.255)
  fi
fi
if [[ "$SIM_MODE" -eq 0 && "$HAS_NO_GT" -eq 0 ]]; then
  TRIG_ARGS+=(--no-gt)
fi

echo "Dashboard: http://127.0.0.1:8080"
echo "Starting DA3 receiver (Ctrl+C to stop)..."
"$PY" "$ROOT_DIR/receiver_da3.py" \
  --model depth-anything/DA3-LARGE-1.1 \
  --capture-mode triggered \
  --recon-mode static_scan \
  "${TRIG_ARGS[@]}" \
  "${PASS_ARGS[@]}" &
RECV_PID=$!

wait "$RECV_PID"
