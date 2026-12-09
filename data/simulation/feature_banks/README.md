# Generated packet-feature benchmarks

These banks contain the actual model-input windows or summaries produced by the auxiliary simulators. Each row has one local target xy_m in meters, a bank-local map_id, and a split code (0 train, 1 validation, 2 test). Load each NPZ with NumPy and allow_pickle=False. Group train and evaluation rows by map. Multiple visits to a map share its RF environment. [Exact row counts](index.csv) · [Map evaluation results](../../../results/simulation/map_benchmarks.csv)

| Bank | Generated experiment | Train / validation / test rows |
|---|---|---:|
| repeat_paths | 32 maps, three traversals of a shared path and shadow field. Histories of 40 frames from 160-frame visits sampled every 12 frames after warm-up | 825 / 231 / 0 |
| perimeter_paths | 144 maps. Trajectories sample five signed-distance bands across the anchor perimeter. Histories of 40 frames sampled every eight frames | 1,904 / 400 / 0 |
| transects | 54 synthetic layouts, three visits to five transects with five stations each | 3,150 / 450 / 450 |
| loops | 324 synthetic layouts, three visits with 28 trial positions per visit | 22,680 / 2,268 / 2,268 |
| world_prior | 30 RF environments drawn from a prior, 24 simulated one-second segments each | 720 / 0 / 0 |
| world_spatial_fit | Same trajectory design, RF parameters selected using spatial-training summaries | 720 / 0 / 0 |
| world_route_fit | Same trajectory design, RF parameters selected using route-training summaries | 720 / 0 / 0 |

**Packet windows.** The two path banks and three world banks store packet_features with shape (rows, 40, 4, 19). Features 0–1 are (RSSI + 60)/10 and (channel − 6)/5. Features 2–3 are HT-LTF and LLTF mean magnitudes in dB, centered at 25 and divided by 8. Features 4–5 are the corresponding magnitude standard deviations divided by 4. Features 6–13 are eight means of the centered HT-LTF magnitude divided by 5. Features 14–17 are log(max(1 − |correlation|², 0.002))/3 at tone lags 2, 6, 12 and 20. Feature 18 is the reception mask. Missing packets have zero features. The magnitude calculation uses 20 log10(max(|coefficient|, 1)) on tones −26…−1 and 2…26.

For path banks, frame and elapsed_us identify the end of each window relative to its own visit. The first possible endpoint is frame 39. The synthetic anchor_xy_m array contains four local X/Y pairs per row. Map numbers divisible by five form the repeat-path validation split. Perimeter-path validation uses maps for which floor(map_id / 5) is divisible by six. Repeat maps draw rectangle sides between 14 and 23 m. Perimeter maps draw sides between 16 and 22 m and start in signed-distance bands [−10, −5], [−5, −1], [−1, 1], [1, 4] or [4, 6] m. Positive distances are inside the perimeter.

The world banks use a common local target design and independent one-second segments identified by map_id and segment. Each segment contains 40 samples spaced 25 ms apart. The prior has 12,288 parameter draws. The two fitted variants each select 40 draws using training observations and simulate 30 of those environments. The two evaluation protocols used identical prior data, so both use world_prior. These three banks release generated features and target labels. The experimental anchor layout and calibration observations are omitted. Treat the fitted variants as conditioned synthetic data when comparing methods.

**Summary windows.** The transect and loop banks store summary_features with shape (rows, 4, 36). For each anchor, the 36 columns are the medians of the first 18 packet features over received slots, the 85th minus 15th percentile and the 85th percentile of feature 0, then the standard deviations of features 2–17. Each row summarizes 40 simulated frames and retains the target position at the last frame. Every row carries the four generated anchor_xy_m positions, map ID and visit. The transect bank also stores transect and station. For loops, motion_type is 0 for a stop, 1 for a loop and 2 for a figure eight.

Transect map sides span 14–24 m before perturbation, loop map sides 12–29 m. Both add map-specific shadowing, body occlusion and geometry variation. Transect map numbers modulo 9 and loop map numbers modulo 12 define the split. Remainders 0 and 1 designate validation and test respectively. The smaller loop experiment uses the first 45 training maps in increasing map order. The larger one uses all 270. Each loop model used a calibration derived from training observations. The released feature values precede that calibration.
