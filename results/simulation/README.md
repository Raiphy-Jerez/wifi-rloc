# Synthetic localization benchmarks

On 7,374 held-out decisions where both methods produced an eligible result, the CSI + IMU model had a median horizontal error of **1.361 m**, compared with **5.201 m** for the RSSI baseline. Both methods saw the same four simulated radios and 16-frame history. The learned model also used simulated inertial inputs. These scores measure agreement with simulated trajectory truth. [Metrics](metrics.json) · [Data and splits](../../data/simulation/README.md)

| Full-corruption test population | Decisions | Median (m) | RMSE (m) | P95 (m) | P99 (m) |
|---|---:|---:|---:|---:|---:|
| CSI + IMU v2, all scored windows | 7,392 | 1.361 | 1.704 | 3.051 | 3.990 |
| Historical v1, same windows | 7,392 | 2.964 | 4.081 | 7.687 | 11.058 |
| CSI + IMU v2, eligible for both methods | 7,374 | 1.361 | 1.703 | 3.051 | 3.991 |
| RSSI path loss, eligible for both methods | 7,374 | 5.201 | 6.755 | 12.425 | 16.426 |

The primary test uses 77 whole episodes and scores every fourth frame after warm-up. A current-frame packet and finite output are required for the model availability comparison. Eighteen decision frames received no packet. The simulator delivered 101,223 of 123,200 anchor slots across the full test episodes. RSSI localization uses median pairwise power differences over 16 frames, at least three contributing anchors, a 2.5 m height prior, and a 0.25 m grid over [−4, 24] m on both axes. It fits the path-loss exponent of 2.130196 using 48,801 pairs from the 230 full-stage training episodes.

On the earlier 14-episode, 2,030-window suite, median error was 2.153 m for v1 and 1.363 m for v2. Resampling whole test episodes in pairs gives 95% intervals for the v2 minus v1 median error of [−1.806, −1.435] m on full corruption and [−1.090, −0.547] m on the historical suite (400 resamples, seed 103). Windows overlap within each episode. The simulator’s propagation and sensor assumptions limit how these scores generalize.

The RF-only v2 checkpoint scored 1,372 decisions from 28 test episodes drawn across all four stages. Its median was 0.978 m and P95 was 2.834 m. The easier stages and different scoring stride change the test population.

## Weights and prediction files

Each weight file contains only named, finite float32 arrays for a model's parameters and normalization buffers. The parameter keys match PyTorch state-dictionary names. Loaders check the architecture and use NumPy with pickle disabled. Training epoch numbers count optimizer passes. [Model index](models.json) · [Training curves](training_history.csv) · [Packet encoder metrics](packet_models.json)

| Weights | Architecture and selection | Prediction file |
|---|---|---|
| v2_stage_1 through v2_stage_4 | CSI + IMU Localizer, selected at stages’ epochs 9, 10, 18 and 45. Each stage minimizes validation position RMSE + 0.25 × P95. Stage 4 supplies the reported v2 model | stage_4_windows.npz, historical_33_windows.npz |
| legacy_33 | LegacyLocalizer, 33 sensor features, selected epoch 30. Historical comparator on both primary suites | Same two files. early_33_windows.npz retains the original eight-slot evaluation |
| legacy_24 | Earlier 24-sensor, 26-metadata architecture, selected epoch 27. The loader fills the later input weights with zero | early_24_windows.npz |
| rf_subset | RF-only Localizer on the mixed-stage subset, selected epoch 12 of 15 | rf_subset_windows.npz |
| quick_fused, quick_rf | Fused and RF-only integration fixtures, each selected at epoch 1. The single test episode yields 32 and 33 windows respectively | short_fused_windows.npz, short_rf_windows.npz |
| packet_31, packet_73 | Four-anchor transfer encoders fitted to the same 3,596 synthetic windows with different seeds. Both selected epoch 12 against 744 validation windows | packet_validation_windows.npz |

In each prediction file, episode_number N joins to episode_NNNN in the data index. Frame is the zero-based decision-frame index and elapsed_us matches the corresponding episode clock. The six-column model outputs are X, Y (m), X and Y velocity (m/s), and per-axis position standard deviations (m). The four-column truth uses the same position and velocity order. Model-specific attention arrays have one column per anchor slot. The RSSI file fields within stage_4_windows.npz are rssi_xy_m and common_valid. Its unavailable estimates have two NaNs. The packet encoders output X/Y only and use truth_xy_m for their validation targets. The original eight-slot historical runs and the subsequent matched four-anchor replay are labeled separately.

The training history uses the corrected full-stage training-loss mean. The original logger used an incorrect sample count for that column. Validation metrics and the selected weights came from the training run. The earlier 24- and 33-feature trainers recorded fewer history fields, represented by empty CSV cells.

## Replay

Run these commands from the repository root with NumPy, SciPy and the shared PyTorch training dependencies installed. Use --first-episode for a shorter check. The model replay expands one episode at a time, evaluates the checkpoint and checks each decision against its saved prediction and truth. The RSSI replay refits the exponent and checks every eligible grid estimate.

~~~sh
python results/simulation/replay.py --suite stage_4 --method both
python results/simulation/replay.py --suite historical_33
python results/simulation/replay.py --suite rf_subset
(cd results/simulation && sha256sum -c SHA256SUMS)
~~~

To load a checkpoint in a Python session launched at the repository root, use the model's name from the table.

~~~python
import sys
sys.path.insert(0, "results/simulation")
from load_model import load_model

model = load_model("v2_stage_4")
~~~

For the transfer encoders, import load_packet_encoder from packet_encoder and pass seed 31 or 73. Its forward method takes float32 packet features shaped (batch, 40, 4, 19) and local anchor X/Y shaped (batch, 4, 2), ordered as the lower pair then upper pair by Y, each sorted by X. It returns predicted X/Y, four predicted ranges, four 16-feature anchor embeddings and three signal statistics per anchor. The input schema is documented with the generated feature banks. [Feature bank schema](../../data/simulation/feature_banks/README.md)

The map benchmarks report mean test errors on held-out generated layouts. The transect experiment includes an untrained initialization comparator for each seed. The loop experiment compares 45 and 270 training maps against the same 27 test maps, after feature calibration using training observations. Its CSV scores apply to that calibrated protocol. [Map benchmarks](map_benchmarks.csv)
