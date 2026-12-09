# Synthetic localization data

Each episode contains the simulated radio observations, rover sensors and independent kinematic truth used for training or evaluation. All positions use arbitrary local axes in meters. The four curriculum stages contain 544 episodes and 217,600 frames. Two earlier input formats and a short integration fixture bring the total to 694 episode files and 240,928 frames. A separate set of feature banks preserves generated examples used by packet-based transfer experiments. [Feature banks](feature_banks/README.md) · [Model weights and results](../../results/simulation/README.md)

| Suite | Frames per episode | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Stage 1 · clean channel | 400 | 20 | 6 | 6 |
| Stage 2 · ground reflection | 400 | 20 | 6 | 6 |
| Stage 3 · moderate corruption | 400 | 58 | 19 | 19 |
| Stage 4 · full corruption | 400 | 230 | 77 | 77 |
| Historical · 33 sensor features | 160 | 44 | 14 | 14 |
| Historical · 24 sensor features | 160 | 44 | 14 | 14 |
| Short run · full corruption | 48 | 4 | 1 | 1 |

The two historical formats use the same 72 trajectory seeds and the same split membership. Treat the corresponding episodes as paired realizations. The short run exercises the data pipeline. The RF-only transfer experiment selects 116 train, 24 validation and 28 test episodes from the existing curriculum splits. These 168 episodes are counted once in the table. The split files preserve evaluation order. Keep overlapping windows from an episode in the same partition. [Episode index](episodes.csv) · [Split IDs](splits/) · [Simulator settings](settings.json)

## Reading an episode

Use NumPy with pickle disabled. Array dimensions below use F for frames. The 40 Hz decision clock starts at zero in every file. At the generator level the first decision occurs 20 ms into its frame. Four active radios use slots at 3, 6, 9 and 12 ms. All four transmit on the same channel per frame and cycle through channels 1–11. Each episode has its own local origin.

~~~python
import numpy as np

with np.load("data/simulation/episodes/episode_0001.npz", allow_pickle=False) as d:
    seconds = d["elapsed_us"] * 1e-6
    xy_m = d["target"][:, :2]
    received_per_frame = d["received"].sum(axis=1)
~~~

| Array | Shape and dtype | Meaning |
|---|---|---|
| elapsed_us | F · int64 | Microseconds since the first decision, in increments of 25,000 |
| target | F × 4 · float32 | Local X, Y (m), then X and Y velocity (m/s) |
| anchor_xyz_m | 4 × 3 · float64 | Stationary synthetic anchors, including simulated height |
| channel | F · uint8 | Shared radio channel |
| csi_qi | F × 4 × 2 × 64 × 2 · int8 | Simulated channel coefficients by anchor, training field (LLTF then HT-LTF), subcarrier, then imaginary and real components. Subcarrier order is 0…31 then −32…−1 |
| received | F × 4 · bool | Reception mask. Use this to gate the signals and channel features before inference |
| first_invalid | F × 4 · bool | First two complex samples are invalid during feature extraction |
| rssi_dbm, noise_dbm | F × 4 · int8 | Simulated received power and noise floor in dBm |
| sensor | F × 24, 33 or 40 · float32 | Rover sensor features in the order below |
| sensor_valid | F · bool | Available in the 40-feature format. The first frame lacks a complete integration interval |
| yaw_rad | F · float32 | Simulated trajectory yaw in radians, for diagnostics |

The generator computes hypothetical coefficients even when reception fails. The stored mask controls what the estimator observes. RF power and CSI, sensor values, masks, truth and channel order reconstruct the numeric training inputs exactly, including fixed metadata fields and the unused anchor capacity. Episode IDs replace the generator's internal names.

Sensor columns use zero-based indices. Columns 0–3 give the body attitude quaternion in w, x, y, z order. Columns 4–6 are filtered angular rates in degrees/s divided by 200, 7–9 are filtered acceleration in g, 10–12 are filtered magnetic readings divided by 100, and 13–15 are local accelerations in m/s² divided by 10. Columns 16–18 are roll, pitch and yaw in degrees divided by 180. Columns 19–21 are simulated magnetometer readings divided by 100, 22 is barometric height in meters divided by 100, and 23 is temperature in °C divided by 50.

The 33- and 40-feature formats add raw acceleration in g (24–26), raw angular rates in degrees/s divided by 200 (27–29), inertial temperature divided by 50 (30), pressure relative to 101,325 Pa divided by 10,000 (31), and a temperature-presence flag (32). Columns 33–35 give integrated velocity change in m/s, 36–38 give integrated displacement divided by 0.025 s, and 39 gives the covered fraction of that interval. Two full-stage episodes have unusually large simulated angular rates. Their original finite values are retained.

## Using the shared training code

From the repository root, expand a suite into a new local working directory. The adapter restores the input layout consumed by the window loader, including padded anchor slots, metadata and a zero-based microsecond clock. The generated split manifest points to those local working files. Replace the working-directory names below if they already exist.

~~~sh
python data/simulation/prepare_training.py stage_1 /tmp/rloc-stage-one
python -m training.pretrain --splits /tmp/rloc-stage-one/splits.json --out /tmp/rloc-stage-one-fit \
  --no-rf-only --epochs 10 --lr 0.001 --seed 101 --stride 4 --anchors 4 --samples-per-epoch 384 \
  --batch-size 16 --threads 4 --temporal-pairs
~~~

Choose stage_2, stage_3 and stage_4 in order to continue the curriculum. Each stage initializes from the previous stage's validation-selected weights. The model index gives the stage-specific training settings. Use the released numerical episodes for historical multimodal comparisons. New simulations generate RF-only observations. [Training settings](../../results/simulation/models.json)

To verify file integrity from the repository root, run the following command.

~~~sh
(cd data/simulation && sha256sum -c SHA256SUMS)
~~~
