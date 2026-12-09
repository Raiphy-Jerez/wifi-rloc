# Running the software

Run commands from the repository root. The host uses Python 3.11 or later, a C++17 compiler and a POSIX environment. Install PlatformIO for device builds. Linux serial, termios and curses support are used by the acquisition tools.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e . pytest
./scripts/test_all.sh
./scripts/smoke_train.sh
```

The smoke script exercises RF-only episode generation, training, evaluation and export on whole-session splits. It writes to `artifacts/smoke`. For the larger staged experiment use `./scripts/pretrain_campaign.sh`. The dependency snapshot records the CPU PyTorch wheel variant. To reproduce that installation, use the PyTorch CPU wheel index for the pinned torch version.

## Models and evaluation

| Model | Input | Output | Implementation |
|---|---|---|---|
| Archived simulation-pretrained temporal model | 16 frames of CSI, anchor metadata, masks and sensor features | X/Y, horizontal velocity, per-axis uncertainty | `training/model.py`, `common/model/inference.cpp`, `common/model/generated_model.h` |
| Field radial basis network | 50 signal, fading and CSI features from up to 40 frames across four anchors | Local X/Y in meters | `common/model/park_fingerprint.cpp`, `common/model/field/field_rbf.h` |

The field header holds normalization parameters, Gaussian units and XY readout weights fitted for one anchor layout. The X axis points from A0 toward A1. The firmware estimates position using RF measurements. Its training labels came from an independent receiver. The embedded model and the best host estimator use different algorithms and have separate scores.

`python -m training.export` exports a temporal checkpoint and checks PyTorch/C++ equivalence. `python -m scripts.export_field_rbf MODEL.npz HEADER.h` exports a fitted field network. `python -m scripts.export_park_fingerprint MODEL.npz HEADER.h` supports the separate template-based fingerprint predictor. Both field exporters expect signal, fading and shape blocks in that order.

Use `python -m training.dataset` to split by session or trajectory. Use `python -m training.finetune` for a matched pretrained-versus-real-only experiment on independent sessions. `python -m training.validate` evaluates held-out data. `python -m scripts.evaluate_synthetic_baseline` compares a synthetic checkpoint with a robust RSSI baseline fitted on the training partition. To include a second checkpoint in campaign comparisons, supply `--baseline` to `python -m training.campaign evaluate`. For paired bootstrap intervals, run `python -m training.bootstrap` after evaluating both models.

## Firmware

Configure `config/local_pins.h` from `config/pins.example.h` for the assembled board. The example `config/site_config.json` uses a synthetic 20 m square. `python scripts/configure.py` writes the schedule and anchor geometry. The PlatformIO pre-build hook generates both site constants and model metadata. Changing the anchor schedule requires rebuilding each participating node.

| PlatformIO environment | Function |
|---|---|
| `anchor`, `anchor_a0` … `anchor_a3` | GNSS-disciplined, slotted anchor beacons |
| `usb_bench` | Synthetic record stream for USB throughput and CRC verification |
| `rover_usb_rf`, `rover_usb_fixed` | USB CSI acquisition and the fixed-channel bring-up profile |
| `rover_usb_da_spare`, `rover_usb_da_park_inference` | DA/PPS USB acquisition with optional field model |
| `rtcm_base_relay` | Base-receiver UART to TCP corrections relay |


For the relay target only, place a header named `rloc_relay_credentials.h` in a private include directory. Define `CPS_RTCM_AP_SSID` and `CPS_RTCM_AP_PASSWORD` there as C string literals. Build with `RLOC_RELAY_INCLUDE="$PRIVATE_INCLUDE" pio run -e rtcm_base_relay` to add only that include directory. Each built relay image contains the operator's credentials.

For the field setup and acquisition commands, see [Field acquisition](FIELD_HANDOFF.md). The acquisition tools produce private receiver and timing streams. The binary ABI and clock model are described in [Log format](LOG_FORMAT.md) and [Timing](TIMING.md).
