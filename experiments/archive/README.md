# Field experiment source archive

This archive preserves 201 of the project’s 204 field experiment Python modules and all 11 result-analysis modules. The [implementation index](INDEX.md) describes each one. The project’s original estimators, loss functions, ablations and scoring routines are credited to the passive Wi-Fi radiolocation project. The RF input readers and result joins have been adapted for the public release.

For the supported benchmark, fitted field models and predictions, use [the runnable field experiments](../field/) and [the released results](../../results/field/).

## Run two archived diagnostics

From the repository root, the first command compares the one-second RF fingerprint and pair-comparison estimates on the same reserved fixes. It joins predictions by fix ID and resamples complete spatial cells. It reads the public result tables and writes JSON to standard output.

```sh
python experiments/archive/analysis/check_position_errors.py
```

The RSSI repeatability audit uses only measured training windows. It reports how far apart two fixes were when their received-power fingerprints were closest, subject to a minimum time separation. Create a separate workspace for archived drivers, which read and write paths relative to the current directory.

```sh
ARCHIVE="$PWD/experiments/archive"
export ARCHIVE
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
work=$(mktemp -d)
python "$ARCHIVE/prepare_archive.py" "$work/study"
(cd "$work/study" && python "$ARCHIVE/variants/audit_followup.py")
```

The table audit and workspace builder require NumPy. The repeatability calculation also uses SciPy. Other variants import PyTorch, Matplotlib, scikit-learn, project simulator or training modules, or, for the foundation-model experiment, TabICL with separately supplied weights.

## Inputs and reproducibility

The builder reads [the field data schema](../../data/field/) and creates the following local inputs. The archive itself contains source and documentation only.

| Workspace input | Interpretation |
| --- | --- |
| `spatial/field-splits.json` | The `splits.all` list gives workspace-relative paths to anonymous capture episodes. |
| `spatial/field-blocks/*/episode.npz` | One frame per row. `elapsed_us` is the decision time in microseconds, `channel` is the observed hop, `mask[F,4]` identifies received packets and `length` gives CSI bytes. `raw[F,4,256]` stores signed Q/I pairs in the two training fields. `meta` includes normalized RSSI and receiver noise, channel, local anchor X/Y and available packet metadata. Unavailable metadata for received packets is NaN. |
| `target` in an episode | Local X/Y in meters and X/Y velocity in m/s at released measured windows. Other frames carry NaNs. The target and layout share the public axes. |
| `spatial/spatial-split.csv`, `spatial/dense-training/training-labels.npz` | Published spatial roles and cell assignments, plus measured and interpolated training labels. Historical cache fields named `epochs` contain elapsed microseconds on the same clock. |
| `spatial/layout.json`, `spatial/survey-holds.json` | Anonymous anchor geometry and the channel phase derived from the frame table. Survey intervals use half-open elapsed-time bounds. The archive uses 0 as a local coordinate-frame tag. |
| `truth.csv`, `supplemental-fixes.csv`, `spatial/walk-truth.csv` | Local reference positions with elapsed solution times. The supplemental table is per capture. The walk table contains the released marked fixes. |

The builder follows the released per-anchor packet row pointers and checks frame, channel, anchor and synchronization before reading CSI. The spatial split comes directly from the released window registry. Historical assertions may depend on a particular sample count, a previously fitted selection, or precision finer than the rounded public positions. Collection-derived seeds have been replaced. For comparisons to published scores, use the released split assignments and predictions.

Many drivers consume earlier experiments’ feature caches, checkpoints, validation selections or chronological episode partitions. The builder supplies the spatial inputs above. For chronology, complete refits and model replay, see [the maintained field workflow](../field/). The early neural-training drivers also require a compatible training stack and synthetic checkpoint. The two C++ parity drivers take a locally built library with their specified ABI. The path-loss comparisons read `path_loss_exponent` from a user-supplied `synthetic-calibration.json`.

## Source coverage

| Original script or component | Release treatment |
| --- | --- |
| `prepare_field.py`, `prepare_spatial.py` | Omitted. These converted private navigation and binary logs, applied a survey transform and cut captures by civil time. The public-table builder supplies the spatial schema. |
| `host_source_inventory.py` | Omitted. It catalogued raw archives, receiver identifiers, network addresses and navigation messages. |
| Original analysis scripts `analyze.py`, `build_replay.py`, `export_replay.py` | Omitted. Their inputs and outputs included raw navigation, geographic reference information or rendered media. The eleven archived result analyses are indexed separately. |
| `audit_followup.py`, `host_extra_labels.py`, `host_clock_limits.py` | The first retains the training-only repeatability analysis. The second consumes local supplemental fixes. The third retains the clock regression and expects per-capture `clock-lags.csv` containing relative frame index, zero-based anchor ID, channel, callback delay, receive-minus-send interval and clock rate. The public workspace builder does not generate that optional diagnostic table. |
| Packet replay and native verification | Replay reads screened numeric episodes. Native drivers accept separately built libraries. Original transport decoders, machine profiling identifiers and fitted objects are outside the archive. |
