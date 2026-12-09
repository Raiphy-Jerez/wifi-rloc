# Field localization results

The missed-beacon estimator placed **8 of 38** fixes within 1 m on the spatial test. Its median horizontal error increased from **1.80 m** on those held locations to **5.21 m** when calibrated only on the earlier part of the outing. On the marked walk, four independent block refits gave a **2.77 m** median. All three evaluations use the same four anchors and the same outing.

| Evaluation of missed-beacon estimator | Fixes | Median (m) | Mean (m) | RMSE (m) | P95 (m) | P99 (m) | Max (m) | Within 1 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Held spatial locations | 38 | 1.796 | 2.411 | 2.884 | 5.417 | 5.881 | 5.895 | 8 |
| Later walking fixes, trained only on earlier blocks | 59 | 5.207 | 5.197 | 5.802 | 9.129 | 9.274 | 9.298 | 3 |
| Four held walking blocks pooled | 180 | 2.774 | 3.598 | 4.359 | 8.498 | 9.886 | 10.758 | 12 |

Errors are Euclidean distances in the arbitrary local horizontal plane. The score program takes a percentile over individual fix errors, using linear interpolation between adjacent ranks. It includes every fix registered for each evaluation. Both estimates and reference coordinates are available at their analysis precision. [Predictions](predictions.csv) · [Reference fixes and roles](fixes.csv) · [All metrics](metrics.csv)

## Matched comparisons

| Method | Spatial median (m) | Spatial P95 (m) | Later median (m) | Walk median (m) |
|---|---:|---:|---:|---:|
| Constant anchor center | 7.74 | 12.34 | 10.05 | — |
| Field-calibrated path loss | 7.69 | 13.31 | 6.68 | — |
| Short RSSI fingerprint | 5.21 | 9.61 | — | — |
| One-second RSSI and CSI fingerprint | 3.94 | 6.85 | 6.63 | — |
| Compact radial-basis network | 3.97 | 6.97 | 6.77 | — |
| Two-seed packet network, random initialization | 2.75 | 6.67 | 5.69 | — |
| Same network, synthetic initialization | 2.28 | 6.39 | 5.47 | — |
| Regional calibration | 2.04 | 5.71 | 5.31 | 2.65 |
| Pairwise reference comparison | 1.87 | 5.23 | 5.54 | 2.87 |
| Continued reference comparison | 1.81 | 5.49 | 5.22 | 2.83 |
| Continued comparison plus missed beacons | 1.80 | 5.42 | 5.21 | 2.77 |
| Joint RF and position likelihood | 2.31 | 4.40 | 4.20 | 2.85 |
| Local reference reconstruction | 2.24 | 6.07 | 5.72 | 3.02 |

A dash denotes an unavailable refit. The scratch and pretrained packet networks share architecture, field splits, two seeds and evaluation fixes. Additional changes to calibration, comparison training and reference weighting contribute to the 1.80 m result. Some exploratory recipes gave their new component zero weight and reproduced the incumbent's predictions. The method count includes such controls, initializations and coverage studies.

## Split construction

**Spatial locations.** Positions fall into 2 m cells. The original allocation retained calibration cells at the surveyed anchor and center neighborhoods and during anchor occupations. It stratified other occupied cells into quadrants around the median measured position, then allocated approximately 17% of eligible cells in each quadrant to each evaluation role. All test fixes remained. Validation fixes within 0.65 m of a test fix became buffer fixes, followed by training fixes within 0.65 m of either held role. The frozen initial cell map reproduces the final 278 training, 29 validation, 38 test and 7 buffer assignments. The final training, validation and test roles occupy 67, 14 and 14 distinct cells. [Cell allocations](spatial_cells.csv) · [Split reconstruction](../../experiments/field/splits.py)

The one-second fingerprint and packet networks supplement the 278 spatial training fixes with 836 interpolated labels from 209 consecutive training pairs. Both endpoints are in the same recording and about one second apart, with displacement and measured velocities consistent. The segment stays in training cells, clears the separation buffer and uses histories disjoint from the protected roles. The final missed-beacon calibration uses measured training fixes only.

**Earlier-to-later transfer.** The chronological registry contains 259 training fixes, 28 validation fixes, six guard fixes and the final 59 test fixes. The earlier/later refit of the selected host recipe uses only the 259 training fixes and any eligible interpolation between them. Its hyperparameters came from spatial validation. The final 59 points have one-second spacing. The training RF ends 33.025 s before the start of the held RF block. Nine of those 59 test fixes also appear among the spatial 38. Earlier field-calibrated baselines used chronological validation where specified by their own recipes.

**Four walking folds.** Split the marked 180 fixes into four consecutive groups of 45. Each fit holds out one group, trains on eligible fixes from the other five captures and the rest of this capture, and drops training centers within 5 s of the held group. Measured training counts are 297, 297, 297 and 302. Supplemental training-window counts are 960, 996, 1,004 and 952. Raw RF frames and truth endpoints are disjoint between fit and test within each fold. These fits may use training observations later than the held segment. Of the 180 walking fixes, 32 also occur in the spatial test, all 59 chronological test fixes occur in the walk, and 98 occur in neither earlier test list. [Per-fold supplemental roles](walk_interpolated.csv)

**Whole captures.** For the six methods with `capture352` results, each of six fits removes one entire recording and scores its measured fixes. The `capture_id` of a prediction is the held fold. The six folds pool to 352 distinct fixes. The continued comparator has a 3.17 m pooled median. The one-second fingerprint has a 4.74 m median and 19.56 m maximum.

## Walk behavior and uncertainty

Across the four held walking blocks the missed-beacon estimator's median errors were 2.35, 2.21, 2.84 and 6.39 m. Median error was 2.24 m on the 130 fixes inside the anchor perimeter and 7.11 m on the 50 outside. Every observed estimate within 1 m on this walk was inside the perimeter. The joint RF and position likelihood improves the later-59 median by about a meter while slightly increasing the median over the entire walk.

The 2.5th and 97.5th percentiles of the spatial median under 4,000 resamples of whole held cells were 1.42 and 3.26 m. Across all 256 resamples of the four complete walking blocks the corresponding range was 2.35–5.18 m. Paired resampling keeps the same groups for the missed-beacon model and its predecessor. Their spatial change in median plus one quarter of P95 spans −0.21 to +0.09 m. These ranges quantify sensitivity to the observed cells and blocks. Serial correlation, repeated inspection of the held outcomes, limited exterior training coverage, and the lack of an independent horizontal error estimate for the fixed reference solutions limit what can be inferred. Accuracy at a new site or on another outing remains unmeasured. [Resampling results](uncertainty.csv)

## Data dictionary

| File | Contents |
|---|---|
| [fixes.csv](fixes.csv) | 352 measured fixes. `fix_id` is a one-based ordinal assigned in acquisition order. Join to `data/field/windows.csv` on `capture_id,frame_index`. Both tables share decision and solution elapsed microseconds. The reference solution is 5 ms after the nominal RF decision. `truth_x_m,truth_y_m` use the saved analysis precision. The field-data table rounds to centimeters. Four separate walk-role columns give each fix's membership in every refit. |
| [predictions.csv](predictions.csv) | 21,320 coordinate pairs indexed by `method,evaluation,fix_id`. Join to the truth table on `fix_id`. The 422 method/evaluation combinations comprise 92 spatial validation sets, 154 spatial test sets, 10 chronological validation sets, 152 later test sets, eight walk sets and six whole-capture sets. Each combination covers its complete registered fix set. |
| [methods.csv](methods.csv) | Descriptions of 162 methods, controls, individual seeds and training-coverage settings. |
| [metrics.csv](metrics.csv) | 514 rows. Includes per-fix aggregate metrics, walk blocks and strata, and individual whole-capture folds. `within_half_m` and `within_one_m` are inclusive counts. |
| [anchors.csv](anchors.csv) | Local X/Y in meters and canonical `anchor_id` **0 blue, 1 green, 2 red, 3 yellow**. The same IDs, order and coordinate resolution are used in `data/field/anchors.csv`. |
| [coverage_training.csv](coverage_training.csv) | Exact measured training membership for each nested training-cell subsample and evaluation. Spatial validation and spatial test for a given subsample share the training IDs listed under `reserved38`. |
| [validation_trials.csv](validation_trials.csv) | 140 archived tuning trials in 13 studies, each scored on the 29 spatial validation fixes. `selected` flags the retained configuration. Trial metrics are archived summaries. The other metrics file is independently computed from published coordinates. |
| [walk_interpolated.csv](walk_interpolated.csv) | 1,124 candidate supplemental windows in the whole-capture pool. Four role columns identify which enter each walking fold. Endpoint IDs link to measured truth. |
| [spatial_model_replay.csv](spatial_model_replay.csv) | Continuous inference at 17,372 eligible frames from the single spatially calibrated estimator. `fix_id` is blank where a frame has no registered measured fix. `available_elapsed_us` is frame closure and excludes host compute latency. Replay includes training locations. The independent temporal and walk refits are in the prediction table. |

The [experiment guide](../../experiments/README.md) gives executable commands for RF replay, baseline fitting, synthetic-versus-scratch field fitting, the missed-beacon refits and scoring. Exploratory entries retain their final comparable positions, selected validation trials or coverage memberships. Internal optimizer trajectories, individual hyperparameter checkpoints, exploratory plots and training-only device diagnostics are outside these tables.
