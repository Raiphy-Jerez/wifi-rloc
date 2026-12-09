# Binary log and beacon ABI — version 1

The wire tables also document optional legacy record types for decoding historical logs. For the actual RF-only public dataset, use the [measured data dictionary](../data/field/README.md).

All fields are packed, little-endian, IEEE754 binary32/binary64, two's complement integers. Native host parsers explicitly use `<`; no platform padding. Struct definitions: `common/protocol/wire.h`; independent Python descriptions: `common/protocol/records.py`. Integer format `B/b`=8, `H/h`=16, `I`=32, `Q/q`=64 bits. `f/d`=32/64-bit float.

Every stream record is `[30-byte Header][payload_length bytes][uint32 CRC32]`. CRC is standard reflected IEEE CRC32 (polynomial 0xEDB88320, initial/final XOR all ones), matching Python zlib, covering the complete header and payload. A beacon additionally has its own CRC over all but its final four bytes. Header magic 0x4C535043, beacon magic 0x31535043. Version/length mismatch, bad CRC or incomplete records fail strict parsing. Recovery mode scans for the next complete valid header/CRC, reports no fabricated record; training uses strict mode.

The USB field logger streams records to the capture host. Historical log readers also accept the original stream files. Record types are 1 (RF), 2 (legacy IMU), 3 (legacy environment), 4 (GNSS or reference), 5 (health), 6 (PPS), 7 (legacy neural estimate), 8 (raw NMEA), 9 (legacy configuration), and 10 (field X/Y estimate). Only sanitized numerical observations and relative time are distributed in the measurement tables.

Header flags bit0=time mapper locked at record epoch. UTC may be a stale extrapolation while unlocked; never use it as locked truth. Record sequence is global across streams, allocated by the logger. Producer-side queue drops are counted, not necessarily sequence-numbered; both counters and gaps matter. RF header local time is actual CSI callback time, GNSS header local time is UART sentence callback time, IMU header local time is the interrupt sample count extended onto the local 64-bit clock. Receiver epochs and RX hardware counters remain separate fields.

## Common header

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 4 | magic | `I` |
| 4 | 1 | version | `B` |
| 5 | 1 | record_type | `B` |
| 6 | 2 | payload_length | `H` |
| 8 | 8 | ESP_local_us | `Q` |
| 16 | 8 | PPS_UTC_us | `q` |
| 24 | 4 | record_sequence | `I` |
| 28 | 2 | flags | `H` |

Total: **30 bytes**.

## Versioned anchor beacon

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 4 | magic | `I` |
| 4 | 1 | version | `B` |
| 5 | 1 | anchor_id | `B` |
| 6 | 2 | length | `H` |
| 8 | 4 | coordinate_frame_id | `I` |
| 12 | 8 | UTC_second | `q` |
| 20 | 8 | localization_frame | `Q` |
| 28 | 1 | channel | `B` |
| 29 | 1 | beacon_sequence | `B` |
| 30 | 1 | PPS_lock | `B` |
| 31 | 1 | time_source | `B` |
| 32 | 4 | clock_RMS_us | `f` |
| 36 | 4 | clock_ppm | `f` |
| 40 | 8 | scheduled_UTC_us | `q` |
| 48 | 8 | send_UTC_us | `q` |
| 56 | 8 | send_ESP_local_us | `Q` |
| 64 | 12 | position_ENU | `3f` |
| 76 | 12 | velocity_ENU | `3f` |
| 88 | 16 | quaternion_wxyz_body_to_NED | `4f` |
| 104 | 12 | position_uncertainty_ENU | `3f` |
| 116 | 1 | position_source | `B` |
| 117 | 2 | state_flags | `H` |
| 119 | 4 | beacon_CRC32 | `I` |

Total: **123 bytes**.

Coordinate frame ID must match the site; all positions/velocities/uncertainties are ENU meters / meters per second. Quaternion is scalar-first body-to-NED, with a separate attitude-valid bit. Position-source enum SURVEYED=0, RTK_FIXED=1, RTK_FLOAT=2, GPS=3, OTHER=4. State bits: 0 position, 1 velocity, 2 attitude, 3 uncertainty, 4 Wi-Fi phase center corrected. Ground anchors assert position+zero velocity, source SURVEYED; do not assert unmeasured attitude/uncertainty/phase-center correction. Time source=1 denotes GNSS UTC/PPS, lock is separate.

## RF metadata (after beacon)

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 4 | WiFi_RX_counter_us | `I` |
| 4 | 6 | source_MAC | `6s` |
| 10 | 1 | RSSI_dBm | `b` |
| 11 | 1 | noise_floor_dBm | `b` |
| 12 | 1 | channel | `B` |
| 13 | 1 | secondary | `B` |
| 14 | 1 | MCS | `B` |
| 15 | 1 | PHY_rate | `B` |
| 16 | 1 | bandwidth | `B` |
| 17 | 1 | STBC | `B` |
| 18 | 1 | short_GI | `B` |
| 19 | 1 | FEC | `B` |
| 20 | 1 | aggregation | `B` |
| 21 | 1 | antenna | `B` |
| 22 | 1 | RX_state | `B` |
| 23 | 1 | AMPDU_count | `B` |
| 24 | 1 | sig_mode | `B` |
| 25 | 1 | first_word_invalid | `B` |
| 26 | 2 | packet_length | `H` |
| 28 | 2 | CSI_length | `H` |

Total: **30 bytes**.

RF payload = **123-byte beacon +30-byte metadata +384 raw int8 bytes =537 bytes**. `CSI_length` gives the number of original valid buffer bytes; the remainder is zero padding, never a silently truncated CSI buffer. HT20 LLTF, HT-LTF and optional STBC second HT-LTF can occupy up to384 bytes. Unexpected larger buffers are counted/dropped and require a new log ABI/configuration. Preserve bytes even when first_word_invalid=1: the first four bytes are invalid hardware data, masked only for features. Complex pairs are **imaginary Q then real I**, signed int8. A normal non-STBC HT20 packet has LLTF 64 complex bins then HT-LTF 64; non-HT has LLTF only; raw STBC data remains retained even though model v1 uses the first two blocks. Bandwidth/PHY metadata selects interpretation, never guess HT40 layout. Each block order is 0…31,−32…−1; DC/guards are retained raw and masked in features. Source MAC, counter and channel join the separate CSI and beacon callbacks. CRC protects the copied beacon and radio fields too.

ESP-IDF rate/MCS/sig_mode/FEC/etc are raw encodings, not interchangeable physical units. HT MCS0 is nominal for these anchors. Hardware RX counter is modulo2^32 µs and independent from CPU callback time; no UTC/TDoA conversion is claimed. See [Espressif CSI format](https://docs.espressif.com/projects/esp-idf/en/v4.4.5/esp32s3/api-guides/wifi.html).

## IMU/AHR payload

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 4 | IMU_interrupt_sample_us_low32 | `I` |
| 4 | 12 | raw_aligned_acc_g | `3f` |
| 16 | 12 | raw_aligned_gyro_deg_s | `3f` |
| 28 | 4 | BMI270_temperature_C | `f` |
| 32 | 12 | filtered_acc_g | `3f` |
| 44 | 12 | filtered_gyro_deg_s | `3f` |
| 56 | 12 | calibrated_filtered_mag_uT | `3f` |
| 68 | 16 | body_to_NED_quaternion_wxyz | `4f` |
| 84 | 12 | roll_pitch_yaw_deg | `3f` |
| 96 | 12 | ENU_linear_acc_m_s2 | `3f` |
| 108 | 6 | BMI270_raw_acc_ADC | `3h` |
| 114 | 6 | BMI270_raw_gyro_ADC | `3h` |

Total: **120 bytes**.

## Mag/barometer payload

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 4 | mag_sample_us_low32 | `I` |
| 4 | 4 | baro_sample_us_low32 | `I` |
| 8 | 12 | driver_aligned_mag | `3f` |
| 20 | 4 | pressure_Pa | `f` |
| 24 | 4 | temperature_C | `f` |
| 28 | 4 | ISA_altitude_m | `f` |

Total: **32 bytes**.

## GNSS payload

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 8 | solution_UTC_us | `q` |
| 8 | 8 | latitude_deg | `d` |
| 16 | 8 | longitude_deg | `d` |
| 24 | 8 | GGA_MSL_altitude_m | `d` |
| 32 | 12 | velocity_ENU_m_s | `3f` |
| 44 | 12 | GST_accuracy_ENU_m | `3f` |
| 56 | 1 | position_source | `B` |
| 57 | 1 | fix_quality | `B` |
| 58 | 1 | truth_eligible | `B` |
| 59 | 1 | receiver_role | `B` |

Total: **60 bytes**.

GNSS receiver_role 0=production navigation/time receiver, 1=external training truth receiver. `source` identifies positioning mode, not receiver port. GGA quality=4 fixed RTK, 5 float RTK; other quality codes retain their NMEA meaning. RMC-only outputs lack altitude/GST/fix quality and cannot establish precision truth. GST latitude/longitude standard deviations are swapped explicitly to North/East. Unknown altitude, accuracy or velocity is NaN. `truth_eligible` requires external role, fixed RTK and known horizontal precision; dataset admission also checks actual accuracy thresholds, frame, epoch gaps and finite velocity. Retain all raw NMEA so merging can be reprocessed.

## PPS/clock payload

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 8 | PPS_edge_ESP_us | `Q` |
| 8 | 8 | associated_solution_epoch_us | `q` |
| 16 | 8 | UTC_us_per_local_us | `d` |
| 24 | 4 | fit_RMS_us | `f` |
| 28 | 4 | rejected_count | `I` |
| 32 | 1 | locked | `B` |
| 33 | 1 | receiver_source | `B` |

Total: **34 bytes**.

Raw edges have epoch=0/lock=0 and source 0=main GNSS, 1=external RTK. Association records have solution epoch/rate/RMS/rejection counters; association offset policy is part of the run configuration. Default rate1 in a raw-edge record is not a fit. Main GNSS fits supply the common rover clock for all streams.

## Health payload

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 4 | code | `I` |
| 4 | 4 | rf_drop | `I` |
| 8 | 4 | imu_drop | `I` |
| 12 | 4 | join_miss | `I` |
| 16 | 4 | SD_errors | `I` |
| 20 | 4 | TX_errors | `I` |
| 24 | 4 | free_heap_bytes | `I` |
| 28 | 4 | minimum_heap_bytes | `I` |
| 32 | 4 | PPS_edge_queue_drop | `I` |
| 36 | 4 | inference_missed_frames | `I` |

Total: **40 bytes**.

## Prediction payload

| Offset | Bytes | Field | Encoding |
|---:|---:|---|---|
| 0 | 8 | frame | `Q` |
| 8 | 24 | NN_x_y_vx_vy_sigmaX_sigmaY | `6f` |
| 32 | 32 | anchor_attention | `8f` |
| 64 | 4 | temporal_inference_cost_us | `I` |
| 68 | 1 | valid | `B` |

Total: **69 bytes**.

Legacy type 9 records contain sensor calibration and configuration as UTF-8 JSON. The field rover uses RF and GNSS.

Raw NMEA payload: byte0 receiver role (0 main,1 external), followed by the original sentence bytes (including `$`, checksum and optional CR), without newline/NUL. The common header preserves UART callback and PPS-mapped epochs; RMC/GGA/GST text contains the receiver solution epoch. Logging arbitrary NMEA does not imply that sentence passed checksum or supplies usable truth.

Dataset NPZ stores compact int8 `[frame,8,384]` CSI, uint16 lengths, float32 metadata, per-packet masks, float32 sensor histories, frame decision UTC epochs, targets, explicit truth sources/accuracies, session/trajectory IDs and channel. It retains original binary paths in sidecar provenance. Model v1 chooses the latest beacon sequence within a frame, while every duplicate remains in the raw logs. Dataset windows never bridge timestamp gaps or leaked train/test neighborhoods.

## Feature contract v2

Raw beacon/log ABI above stays version 1; none of the original observations is discarded. Re-conversion emits NPZ `feature_version=2`,38 metadata and40 sensor fields. Added fields describe each beacon's scheduled TX-to-decision offset and high-rate ENU acceleration preintegration (delta-v, delta-p/.025, coverage). Binary IMU samples, not UART arrival times or target positions, supply preintegration. Per-sensor ENV sample counters are checked individually so a fresh magnetometer callback cannot hide stale barometer values. RF features become18 columns, adding tone frequency, LTF identity and validity; exact order is in MODEL.md. V1 NPZ can be loaded for baseline comparisons with explicitly missing preintegration, while original binary logs can be reprocessed to recover it.

## USB field positioning record

The purple rover firmware profile `rover_usb_da_park_inference` emits record type 10 for valid position estimates. The packed 32-byte payload uses `<BBHIQ2fII` and a normal version-1 CRC-protected record header.

| Offset | Encoding | Meaning |
| ---: | --- | --- |
| 0 | B | Payload version 1 |
| 1 | B | History span in frames, 16–40 |
| 2 | H | Reserved, zero |
| 4 | I | Local model output frame 2, A0 at the origin and A1 along positive X |
| 8 | Q | Last input localization frame |
| 16 | 2f | Site X and Y in meters |
| 24 | I | Microseconds for the current frame's feature update and neural inference |
| 28 | I | Cumulative rejected-late and queue-full field inference packet count |

The worker closes the input frame after an additional 5 ms for CSI and beacon matching. A separate task predicts X/Y from recent RF history. The firmware records the last input frame, computation time and drop counter alongside the position. The field dashboard displays X/Y in meters and the age of the latest valid estimate.

The public model header lives in `common/model/field/field_rbf.h`. Its 128 radial basis units encode the calibration from a single four-anchor layout. Relocating anchors or changing their IDs requires a new calibration. The binary capture envelope is a private acquisition format. Public measurement tables use arbitrary local X/Y and elapsed time.
