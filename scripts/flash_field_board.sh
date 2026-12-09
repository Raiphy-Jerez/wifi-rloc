#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  a0|a1|a2|a3) target="anchor_$1" ;;
  anchor_a[0-3]|rtcm_base_relay|usb_bench|rover_usb_rf|rover_usb_fixed|rover_usb_da_spare|rover_usb_da_park_inference)
    target="$1" ;;
  *) echo "Usage: $0 TARGET SERIAL_PORT" >&2; exit 2 ;;
esac

port=${2:?Specify the serial port of the board to flash}
[[ -c "$port" ]] || { echo "Expected a serial device" >&2; exit 2; }
exec pio run -e "$target" -t upload --upload-port "$port"
