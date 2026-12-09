# Reproducing the field experiments

Run these commands from the repository root with Python 3.11 or later, NumPy, SciPy and CPU PyTorch. The spatial decoder reads the released field packets. The other experiments use the released tables and numeric arrays. No weight downloads are needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/field/splits.py
python experiments/field/replay.py --check
python experiments/field/refit_reception.py
python experiments/field/fingerprint.py
python experiments/field/packet_comparison.py
python experiments/field/score.py --method missed_beacon
python experiments/field/uncertainty.py
```

| Program | What it reproduces |
|---|---|
| [replay.py](field/replay.py) | The spatially calibrated estimator from received powers, channels and complex CSI. By default it decodes 29 validation and 38 test windows. Use `--all-frames` for continuous replay. `--check` compares the coordinates after inference. Without that flag the output is CSV. |
| [refit_reception.py](field/refit_reception.py) | Fits the final missed-beacon likelihood independently for the spatial split, early-to-late split and each of four walk folds. It uses the released fold-specific first-stage predictions and the training-role measurements. |
| [fingerprint.py](field/fingerprint.py) | Fits the 50-feature, one-second kernel fingerprint baseline on measured and interpolated training windows. Runs the spatial and chronological fits separately. |
| [packet_comparison.py](field/packet_comparison.py) | Fits the same packet network from random and synthetic initialization. Both seeds and the validation-selected training schedules are retained. `--partition spatial` runs only the spatial comparison. |
| [splits.py](field/splits.py) | Reconstructs the buffered spatial assignment from the frozen cell allocation and checks the chronological and walking memberships. |
| [score.py](field/score.py) | Joins predictions to truth by anonymous fix ID, checks each evaluation has exactly the required fixes, and computes metrics. With no method filter it reproduces the full metrics table. |
| [uncertainty.py](field/uncertainty.py) | Resamples complete cells or time blocks, keeping predictions from competing methods paired at each fix. |

## From received packets to position

Each input history ends at the nominal decision frame. The decoder uses up to 40 consecutive 25 ms frames, requires at least 16, and requires at least one packet from each anchor in the last 16 frames. Frame breaks reset history. The transmitted channel is read from the frame table. Packet pointers in that table choose the accepted observation when multiple packets arrive in one slot. The anchor dimension throughout this directory is **0 blue, 1 green, 2 red, 3 yellow**.

Two packet encoders summarize the power and complex response from both Wi-Fi training fields. A pairwise model estimates which side of each measured reference the query lies on and its displacement. The decoder searches each local axis at 0.05 m spacing, weights training cells and adjusts reference weights using channel-conditioned packet distributions. Two spatially adapted encoders provide a regional position estimate. The comparator blend uses three parts comparison to one part regional estimate, with a correction from the continued ordinal training.

The last stage counts an anchor's scheduled transmission as eligible when **another anchor** was heard in the same frame. For each of four anchors, it aggregates three channel bands (1–4, 5–7, 8–11). The spatial calibration saw 44,004 eligible slots and 3,152 misses on 278 measured training fixes. Binomial regression conditions reception on observed power. A 4 m spatial kernel fits local residual log odds, with less weight on heavily sampled cells. Multiplying this reception likelihood, at gain 1.5, into a position prior with 2 m standard deviation gives the posterior mean X/Y. This is a host implementation. The smaller radial-basis network has separate accuracy results.

## Released inputs

| File under `field/` | Schema and units |
|---|---|
| `inputs/fingerprint_windows.csv` | 2,367 training and evaluation windows. The spatial experiment has 1,114 training windows, 29 validation and 38 test. The chronological experiment has 1,127 training and 59 test. Measured rows join by `fix_id`. Interpolated rows give both endpoint IDs and the fraction between solution times at the RF decision. Positions are local meters. Capture, frame and decision time join to the measured frames. |
| `inputs/packet_training.npz` | `features` holds 13,904 distinct four-anchor RF frames, each with 19 float32 values per anchor. `window_lookup` contains 40 dictionary indices per CSV row. `layout_xy_m` holds the corresponding four local anchor positions. The dictionary indices identify RF feature values. |
| `inputs/reception.csv` | Per measured fix and history definition, 12 eligible counts, 12 received counts and 12 received-power features. Example column `received_a0_b1` is blue on channels 1–4. Power is normalized as (dBm + 60) / 10, with two pseudo-observations at the anchor's median power. The earlier/later histories reset at their own block boundaries. |
| `model/network_arrays.npz` | 120 numeric learned tensors. Each key has a model family, seed and named PyTorch layer parameter. Two synthetic encoders, two regional encoders and four pair-comparison heads are reconstructed by [model.py](field/model.py). |
| `model/reference_arrays.npz` | The 278 spatial training coordinates, local anchor layout, training-cell weights, feature scales, 144-component reference features and 2,160-component packet-distribution features. Also includes the regional encoder's kernel readout, projection directions and quantiles. |
| `model/reception_map.npz` | A local X/Y grid of 13,570 cells, a 12-component log-odds correction at every cell and 12 three-coefficient power regressions. |

The fingerprint columns comprise five signal features (centered median powers in anchor order and 0.4 times mean power), nine fading features (the same construction on upper quantiles, then four upper-minus-lower spreads) and nine spectral descriptors per anchor. The spectral descriptors summarize magnitude variation, slope, adjacent-bin differences and phase curvature for each training field, followed by the difference in normalized magnitudes across fields. The kernel weights signal, fading and spectral blocks by 1, 0.35 and 0.15. Bandwidth is 1.7 and the ridge penalty is 0.015 scaled by cell occupancy and interpolation weight.

Each packet descriptor contains normalized power and channel, mean and spread of both training-field magnitude responses, eight spectral band summaries, four frequency-lag correlations and a presence flag. Zero vectors pad early histories and missing packets. The matched pretraining comparison starts at two released synthetic encoder states learned from 116 training and 24 validation episodes. Field fitting uses two seeds (31 and 73). Full simulator pretraining and the historical search for every exploratory recipe are outside these reproduction commands. The [result tables](../results/field/README.md) retain the corresponding measured predictions and scoreable comparisons.
