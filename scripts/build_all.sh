#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec pio run -e anchor -e anchor_a0 -e anchor_a1 -e anchor_a2 -e anchor_a3 \
    -e usb_bench -e rover_usb_rf -e rover_usb_fixed -e rover_usb_da_spare \
    -e rover_usb_da_park_inference -e rtcm_base_relay "$@"
