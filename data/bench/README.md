# Bench measurements

These are hardware bring-up captures. They are separate from the scored field session. Do not mix them into field training or validation.

- `rf_sessions.csv` covers each receiver capture, including captures without CSI. The corresponding `rf_NN.npz` exists for sessions with RF observations. Rows preserve file order. Callback queues occasionally delivered records out of timestamp order. For chronological processing, stable-sort on `elapsed_us`, which is relative to the earliest local timestamp of any CRC-valid record in that receiver capture.
- `csi_qi` is signed 8-bit receiver output in native Q,I order, zero-padded to 384 bytes. Slice each row to `csi_bytes` before interpreting it. The other columns report the radio and clock metadata at reception.
- `gnss_quality.csv` gives ordered, checksum-valid GGA observations, fix quality, satellite count and HDOP.
- `corrections.csv` counts CRC-valid correction messages by RTCM message type. An independent ordinal identifies each input stream within each table. Those ordinals do not link the independent radio, GNSS and correction files.

The GNSS tables exclude satellite identifiers, ephemerides, coordinates, absolute times and correction payloads. No hardware addresses or ambient wireless traffic are included. This export preserves RF observations and receiver-health evidence for bench analysis.

To generate equivalent files from your own instrument captures, run `PYTHONPATH=. python data/bench/prepare.py INPUT OUTPUT` from the project root.
