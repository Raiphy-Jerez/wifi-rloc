# Passive Wi-Fi radiolocation

Can four Wi-Fi transmitters locate a moving receiver that never sends a ranging request? This project includes the ESP32-S3 firmware, radio-channel simulator, training software and field measurements used to investigate that question.

Four GNSS pulse-per-second clocks align independent beacon broadcasts. Each 25 ms frame uses one channel and four anchor slots. Hopping through channels 1–11 gives a 275 ms sweep. A hand-carried receiver with an external dipole recorded channel state information (CSI) and packet metadata. An RTK receiver supplied reference fixes. The field estimator uses the passive Wi-Fi observations and the surveyed anchor layout. The field receiver had no IMU or barometer. The firmware in this release is for the standalone radio hardware. Historical simulation arrays retain sensor measurements for replay.

Read the full paper, [Outdoor Wi-Fi Localization Using Four Ground Anchors and a Passive Receiver (PDF)](docs/CPS_Final_Report.pdf).

## Measured horizontal error

| Evaluation | Scored fixes | Median | P95 | P99 | Maximum |
|---|---:|---:|---:|---:|---:|
| Held-out locations | 38 | 1.80 m | 5.42 m | 5.88 m | 5.89 m |
| Later route with earlier calibration only | 59 | 5.21 m | 9.13 m | 9.27 m | 9.30 m |
| Four separately held-out walk blocks | 180 | 2.77 m | 8.50 m | 9.89 m | 10.76 m |

The three rows use different training splits and refits from one field outing. Every eligible fix counts within its protocol. Across the four walk blocks, median error was 2.24 m inside the anchor perimeter (130 fixes) and 7.11 m outside (50). The held-out data were examined during development. A second independent collection is needed to measure generalization. Sub-meter median accuracy, formation spacing between two moving receivers, and onboard performance of the best field estimator remain open questions.

In a matched training experiment, synthetic pretraining improved median error on the 38 reserved fixes from 2.75 m to 2.28 m. The 1.80 m result also uses the site-specific reference comparison and information from scheduled beacons the rover missed.

## Repository guide

| Path | Contents |
|---|---|
| [data/field](data/field/) | Measured CSI, relative timing, reference fixes, surveys and split assignments |
| [data/bench](data/bench/) | Hardware bring-up RF, GNSS fix quality and correction-message counts |
| [data/simulation](data/simulation/) | Synthetic datasets and their documentation |
| [experiments](experiments/) and [field results](results/field/) | Field analysis, validation and held-out predictions |
| [simulation results](results/simulation/) | Simulation-trained model results |
| [simulator](simulator/) and [training](training/) | Synthetic data generation, training and evaluation |
| [firmware](firmware/), [common](common/) and [config](config/) | Device firmware, wire formats, timing, RF features and configuration |

Measured positions use arbitrary local axes in meters. The data describe timing through elapsed values and anonymous record identifiers. Field fixes are reference labels for training and evaluation. A model estimating a new position should consume only inputs available to the receiver at that point. Use the released split assignments for comparisons.

## Reproduce the field result

From the checkout root, install the Python project dependencies and run the commands below. `data/field/verify.py` checks the measured dataset. The score command reads the released prediction tables. The replay makes new spatial predictions using the released frozen field model and checks them against the archived estimates.

```sh
python -m pip install -e .
python data/field/verify.py
python experiments/field/score.py --method missed_beacon
python experiments/field/replay.py --check
```

The [experimental source archive](experiments/archive/README.md) documents additional variants, input requirements, and which analyses can be rerun from the public tables. The [field results guide](results/field/README.md) explains each evaluation and its denominator.

For synthetic datasets, checkpoints and independent replay commands, see the [simulation data guide](data/simulation/README.md) and [simulation results guide](results/simulation/README.md). The host test suite runs with `python -m pytest -q` after installing pytest and a C++ compiler.
