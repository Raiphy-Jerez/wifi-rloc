# Field position estimator

The practical host model predicts local X/Y from passive Wi-Fi. It compares each received packet history with measured training references, then uses the pattern of missed scheduled beacons to refine the estimate. The frozen spatial fit used 278 measured training fixes. Its median horizontal error was 1.796 m across 38 held-location fixes. A separate earlier-only fit reached 5.207 m on 59 later fixes. Four separate walking folds reached 2.774 m across 180 fixes. [Complete results and split roles](../../results/field/README.md)

From the repository root, with NumPy, SciPy and CPU PyTorch installed, run:

```sh
OPENBLAS_NUM_THREADS=1 python experiments/field/replay.py --check
OPENBLAS_NUM_THREADS=1 python experiments/field/refit_reception.py
python experiments/field/score.py --method missed_beacon
```

The first command decodes the 67 reserved validation and spatial test windows directly from the public CSI, RSSI and channel observations. It checks the resulting coordinates after inference. Omit `--check` to print a prediction CSV. Use `--all-frames` to decode every eligible frame in the six captures. Anchor ID and array order are **0 blue, 1 green, 2 red, 3 yellow**. The input packet table and prediction table join on `capture_id,frame_index`. [Field measurements](../../data/field/README.md)

The second command refits the reception correction for the spatial, chronological and four walking folds. It uses measured RF counts, training coordinates and the released fold-specific first-stage estimates. The third command joins the published predictions to measured reference X/Y, verifies complete coverage and computes the error distribution.

The preceding [experiment guide](../README.md) documents the input features, model parameters, baseline and matched synthetic-versus-scratch fitting commands. The accuracy results describe one outing with repeated inspection of its held partitions.
