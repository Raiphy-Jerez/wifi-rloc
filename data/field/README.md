# Measured field data

Six captures from one outing contain **65,395 received RF observations**, **484 rover GNSS solutions** and **352 measured, frame-aligned localization windows**. RF observations include the complete complex channel state information (CSI). Each capture includes all four anchor radios and all eleven Wi-Fi channels. Capture IDs 1–6 follow acquisition order.

| Capture | RF observations | Synchronized RF | Analysis frames | Frames with all 4 anchors | GNSS solutions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13,912 | 13,866 | 4,193 | 2,807 | 110 |
| 2 | 2,816 | 2,767 | 770 | 535 | 25 |
| 3 | 7,789 | 7,746 | 2,096 | 1,599 | 58 |
| 4 | 2,883 | 2,831 | 758 | 600 | 25 |
| 5 | 3,431 | 3,376 | 911 | 706 | 29 |
| 6 | 34,564 | 34,475 | 9,237 | 7,310 | 237 |
| **Total** | **65,395** | **65,061** | **17,965** | **13,557** | **484** |

## Read a measured window

Run this from the repository root with Python and NumPy. It selects the first reserved spatial test fix and recovers each observed complex spectrum in its history. A frame may have fewer than four observations.

```python
import csv
from pathlib import Path

import numpy as np

root = Path("data/field")
with (root / "windows.csv").open() as stream:
    window = next(r for r in csv.DictReader(stream) if r["spatial_role"] == "test")
capture = int(window["capture_id"])
first = int(window["history_start_frame_index"])
last = int(window["frame_index"])
with np.load(root / f"capture_{capture:02}" / "rf.npz", allow_pickle=False) as rf:
    use = rf["synchronized"] & (rf["frame_index"] >= first) & (rf["frame_index"] <= last)
    qi = rf["csi_qi"][use].astype(np.float32)
    spectrum = qi[:, :, 1] + 1j * qi[:, :, 0]
    frame, anchor, channel = (rf[k][use] for k in ("frame_index", "anchor_id", "channel"))
print(spectrum.shape, window["x_m"], window["y_m"])
```

Run `python data/field/verify.py` to check numeric array types, lengths, archive members, frame-to-packet joins, reference labels and separation between spatial roles. Each synchronized RF spectrum and its frame/anchor presence mask were also matched against the field analysis inputs during export.

## Coordinates and timing

The origin is the blue anchor. Green lies along positive X. Local X/Y positions are in meters, reported at centimeter resolution. Z is a local vertical displacement relative to the survey reference. Horizontal velocity components use the same rotated axes, in meters per second. GNSS antenna occupations provide provisional Wi-Fi anchor locations. The physical antenna offsets were unmeasured.

All `*_elapsed_us` columns share one arbitrary outing time origin, including the gaps between captures. The host and receiver estimates of an event can differ. The separate `logger_local_us` and `edge_local_us` use the first logger record **in that capture** as zero. An edge immediately before the first logger record can be negative. A blank CSV field means unavailable. Each relative frame begins at `frame_index * 25000` microseconds. The nominal decision is 20,000 µs into the frame. A consumer using every in-frame callback can release the result at frame closure, 25,000 µs after frame start.

## RF files

Each `capture_NN/rf.npz` is a NumPy archive of numeric arrays in capture order. Row numbers start at zero. One row is one received anchor beacon with its associated CSI measurement. The capture directory supplies the capture ID.

| Arrays | Type | Meaning |
| --- | --- | --- |
| `csi_qi` | int8, shape (observations, 128, 2) | Receiver training-field samples. The last index holds imaginary Q then real I. The first 64 bins are LLTF and the next 64 are HT-LTF. Native subcarrier ordering within each block is 0…31, −32…−1. All bins, including null and guard bins, are retained. |
| `frame_index`, `scheduled_elapsed_us`, `tx_elapsed_us` | int32 | Relative anchor frame, scheduled transmit slot time and software transmit time. The anchor clock supplies a frame even before the rover locks. |
| `logger_local_us`, `radio_delta_us`, `rover_elapsed_us` | int32 | Rover software callback on the capture-local clock, hardware receive time since the first RF observation in the capture, and callback on the common timebase. A value of −1 in the last array means unavailable. |
| `anchor_id`, `channel`, `repeat_index` | uint8 | Blue 0, green 1, red 2, yellow 3. Primary channel 1–11. Repeat index within the frame is zero throughout. |
| `rssi_dbm`, `noise_dbm` | int8 | Received signal strength (−88 to −11 dBm) and receiver noise floor (−95 to −90 dBm). |
| `synchronized`, `rover_locked`, `anchor_locked` | bool | Synchronized rows have both clocks locked, a successful receive status and a callback in the advertised frame. Among the other 334 rows, 289 precede rover lock and 45 cross a frame boundary. |
| `anchor_clock_rms_us`, `anchor_clock_ppm`, `anchor_time_source` | float32, float32, uint8 | Anchor clock-fit RMS residual in microseconds, estimated rate offset in parts per million and firmware timing-source code (1 throughout). |
| `secondary`, `mcs`, `rate`, `bandwidth`, `sig_mode` | uint8 | Receiver PHY codes for secondary channel, modulation/coding index, rate, channel width and signal mode. All observations use HT20. The rate code is an integer reported by the driver. |
| `stbc`, `sgi`, `fec`, `aggregation`, `antenna`, `ampdu` | uint8 | Receiver metadata for space-time block coding, short guard interval, forward error coding, aggregation, antenna index and aggregated packet count. |
| `rx_state`, `first_invalid`, `packet_length` | uint8, uint8, uint16 | Receive status, CSI first-word-invalid flag and on-air packet length in bytes. Observed values are 0, 0 and 159 respectively. Only the 256 CSI sample bytes per observation are released as signal data. |

`frames.csv` indexes the synchronized analysis input. Each row has `capture_id`, `frame_index`, `decision_elapsed_us`, `channel`, and four `*_row` columns mapping anchor colors to RF row numbers within that capture. **Check for −1 before indexing**. It denotes a missing anchor. Of 17,965 analysis frames, 17,772 have at least one synchronized RF observation. The grid retains missing frames between successive observed frames at most 16 frame steps apart. Larger gaps break a history. `captures.csv` provides the per-capture coverage counts and GNSS callback counts.

## Position references and acquisition quality

- `gnss.csv` contains one row per checksum-verified rover solution. Join on `capture_id` and `solution_elapsed_us`. GGA, RMC and GLL position reports agreed at all 484 epochs. Columns give local `x_m, y_m, z_m`, horizontal `vx_mps, vy_mps`, RMC `speed_mps` and VTG `vtg_speed_mps`. GGA supplied 386 RTK fixed (quality 4), 96 RTK float (5), and two standalone (1) solutions. The file retains satellite count, dimension, horizontal/position/vertical dilution of precision and correction age in seconds. DOP values are dimensionless. The receiver supplied no per-fix position standard deviations.
- `rmc_status` and `gll_status` are receiver validity flags (A = valid). The recorded RMC modes are A = autonomous, F = RTK float, R = RTK fixed. GLL and VTG use A = autonomous or D = differential. `rmc_nav_status` is the separate receiver navigation-status character, V throughout.
- `gnss_callbacks.csv` contains all 939 firmware-decoded updates at 470 distinct solution epochs. Multiple sentences can update one solution. Columns include local position and available horizontal velocity at each update, callback times, rover lock, receiver fix quality, source classification (1 fixed, 2 float, 3 standalone, 4 other), the firmware accuracy-qualification flag and the external-reference role flag. One update lacks height. Partial updates can have blank velocity. The original USB stream covered fewer solution epochs than the direct receiver stream.
- `clock.csv` has 941 PPS fit/status records with callback times, latest pulse edge in both timebases when available, lock flag, timing-input code (0), fit-rate deviation from unity in ppm, RMS residual in microseconds and cumulative rejected updates.
- `health.csv` has 467 logger status samples. It records callback times, event code and device counters for RF and IMU drops, packet/CSI join misses, storage and transmit errors, PPS drops and missed inference. Use differences within a capture for interval counts.
- `markers.csv` retains 24 operator section events with host time, available receiver-time estimates and last observed fix quality. These include setup, center and anchor occupations, the walk and end. `survey_intervals.csv` gives five reviewed stationary intervals used to estimate anchor locations, as half-open elapsed-time ranges. These intervals take precedence over keypress labels when reconstructing the survey. `anchors.csv` gives the resulting four anchor positions, counts of fixed solutions and the 95th percentile horizontal scatter about each occupation median.

## Windows and splits

`windows.csv` has one row per measured analysis label. Each row gives the capture, final frame, inclusive history start, nominal decision time, matching solution time, local X/Y, 2 m cell indices, two split assignments and a marked-walk flag. Each matched RTK fixed solution lies 5 ms after the nominal decision. Histories use up to 40 consecutive 25 ms frames and shorten at segment starts. All 38 spatial test examples have a full second. The original cell and split assignments are preserved independently of decimal rounding.

| Evaluation | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: |
| Spatial cells | 278 | 29 | 38 | 7 buffer |
| Chronological blocks | 259 | 28 | 59 | 6 guard |

The 180 marked-walk windows form an overlapping diagnostic subset. For whole-capture evaluation, hold out a complete capture ID. `interpolated_windows.csv` contains 836 additional spatial-training targets from 209 eligible intervals. Each row gives its capture, history boundaries, nominal decision time, two bracketing measured solution times and linearly interpolated X/Y. Both bracketing fixes belong to spatial training. The split guard keeps the interpolation segment within eligible training cells and separates its RF frames from evaluation histories. These additional labels are derived positions.

The export uses typed measurement fields from checked records. It omits geographic origins, transforms, absolute heights and bearings, civil clocks, receiver uptime origins, satellite sky geometry and IDs, base-station and hardware identifiers, network addresses, free-form text, headers, packet payloads, correction and navigation byte streams, padding and media. Only the numeric CSI samples come directly from the receiver's CSI buffer.

The measured-window `fix_id` joins directly to `results/field/fixes.csv`. IDs run from 1 to 352 in solution-time order.
