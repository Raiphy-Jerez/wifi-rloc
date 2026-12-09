# Field acquisition

Four anchor radios transmit on channels 1–11. The field rover receives their beacons and CSI. An LC29H-DA supplies PPS and independent RTK labels. A stationary LC29H-BS and an ESP32-S3 relay supply corrections. Use a new directory outside the checkout for each acquisition. USB captures, receiver logs, device mappings, survey settings, marker files and calibration metadata are private working data.

## Connect and configure

- The `anchor_a0` through `anchor_a3` profiles use GNSS UART RX on GPIO46, TX on GPIO3 and PPS on GPIO8. A0 is blue, A1 green, A2 red and A3 yellow. After lock, a 250 ms white pulse moves through the four anchors. Powering an anchor from a new source restarts clock acquisition.
- The `rover_usb_da_spare` profile reads the DA pulse on GPIO21. Connect a common ground and separate USB data cables for the DA and CSI rover. The host forwards DA messages to the CSI rover. The purple indicator follows PPS lock. The optional `rover_usb_da_park_inference` profile adds the four-anchor, RF-only position estimator.
- The base relay reads the base UART on GPIO8. Use the base board's UART-output jumper setting for network operation. The orange indicator blinks during survey-in and stays lit while the receiver reports a valid reference. Configure the relay network locally as described in [Software guide](SOFTWARE.md).
- Measure local antenna positions in meters and keep the antenna/reference geometry fixed through each recording. The synthetic square in the example configuration belongs to the simulator. A physical deployment needs its own geometry. Separate anchor surveys and stationary labels from held-out walking measurements.

## Record from the host

Run these commands from the repository root. Set the shell variables to the operator's serial ports, relay hostname and a fresh private output directory. The host must be connected to the relay network. The optional `--join PROFILE` activates a named local NetworkManager profile.

```sh
python -m scripts.field_base --port "$BASE_PORT"
python -m scripts.field_live --da "$DA_PORT" --csi "$CSI_PORT" \
  --relay-host "$RELAY_HOST" "$PRIVATE_CAPTURE"
python -m scripts.field_status "$PRIVATE_CAPTURE"
```

The base query checks the receiver configuration. `--start-survey` explicitly starts a new survey. The dashboard reports correction age, fix quality, time lock, per-anchor reception and drops. Use 1–4 for the individual anchor surveys, C for the center, T/V/E for the training, validation and test walks, P for a pause and Q to flush and finish. Interrupted USB segments retain their partial suffix.

For unattended capture, use `python -m common.protocol.field_capture` with the same two ports, relay host, duration and output directory. For a wired corrections check, `python -m common.protocol.rtcm_relay --base-usb "$BASE_PORT" --rover "$DA_PORT" "$PRIVATE_CAPTURE"` connects the receivers directly. A short single-radio capture uses `python -m common.protocol.usb_capture --port "$CSI_PORT" --seconds 30 "$PRIVATE_CAPTURE"`.

## Interpret the indicators

A PPS lock can coexist with a whole-second association error. Check the receiver's pulse convention and compare channel schedules across nodes. If correction counts increase while the rover stays standalone, check receiver mode, sky visibility and the correction age. If synchronized CSI falls to zero on lock, verify that all boards agree on the same pulse second, channel table and anchor frame ID. Use RTK fix quality and accuracy at the solution epoch for labels. The CSI callback timestamp and the GNSS UART arrival time serve different purposes.

The field network uses physical geometry learned during calibration. Its type-10 position record reports X/Y in meters in model frame 2. This neutral frame ID applies to the released firmware and host tools.
