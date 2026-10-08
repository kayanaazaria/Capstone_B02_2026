# Preprocessing — WiFi CSI fall detection

This directory turns NanoESP32-C6 CSI recordings into filtered windows and
manual per-window labels for the CNN–GRU. The current reference is the Orange
Pi dataset with 1.5-second windows and all 56 amplitude channels.

## Established baseline — 2026-10-07

| Item | Traceable reference |
| --- | --- |
| Raw recordings | dataset_opi/<activity>/*.csv (nominal 4-second trials) |
| Processing implementation | pipeline/preprocess_pipeline_v1.py |
| Saved processing record | processed/now_opi_15win_025_150/manifest.json |
| Before manual labels | processed/now_opi_15win_025_150/shared_filtered/filtered_windows.npz |
| Fall intervals | annotations/fall_intervals.csv (40 fall recordings) |
| Current ML input | processed/now_opi_15win_025_150/manual_labels/filtered_windows.npz |
| Saved ML settings | ../ml_model/experiments/multi_seed_multi_opi_15win_025_150_overlap05_exp_20261007_113142/seed_42/config.json |
| Saved fixed-split test | ../ml_model/experiments/multi_seed_multi_opi_15win_025_150_overlap05_exp_20261007_113142/multi_seed_test_report.json |
| Saved five-fold comparison | ../ml_model/cv_experiments/paired_grouped_5fold_multiseed_20261007_193356/results.json |

The saved manifest contains 1,210 filtered windows shaped [150, 56], from 110
trials and 11 activity classes. Each trial contributes 11 windows. Manual
labeling marks 83 boundary windows ambiguous, leaving 1,127 usable windows.
The pipeline also writes a legacy [150, 12] PCA file named windows.npz. That
file is not the current CNN–GRU input.

The manifest records commit c1c975c3a1b72025161de7e9518bfe0a9f3da9d0 and
git_dirty_at_run_time: true. Preserve the artifact and manifest together.
Treat a later rebuild as a new candidate because the commit does not capture
the uncommitted code that was present when this reference was produced.

## Baseline signal processing

1. Read each trial CSV, coerce numeric fields, remove unusable rows, sort by
   timestamp_us, and interpolate its 56 amplitude channels to a uniform time
   grid based on the trial's median timestamp spacing.
2. Reject trials longer than 6 seconds or with fewer than 30 real samples per
   second.
3. Remove the per-channel baseline with a causal EMA using tau = 3.0 seconds,
   initialized from approximately the first 0.5 seconds.
4. Apply a causal fourth-order Butterworth low-pass filter at 20 Hz. The
   baseline does not apply a Hampel filter.
5. Keep every complete 1.5-second sliding window at a 0.25-second stride,
   resampled to 150 samples × 56 channels. No active-phase selection is used.
6. Save X, activity label y, and trial_id in shared_filtered.

The pipeline's separate PCA and scaler output is fitted on the entire dataset.
Using it during evaluation would leak held-out data. The current ML path reads
the 56-channel manual-label file and fits StandardScaler on training data only.

The window duration, stride, sample count, and filter cutoff are constants in
pipeline/preprocess_pipeline_v1.py. They are not command-line arguments.

## Manual window labels

The activity label in shared_filtered cannot locate the fall within a fall
recording. pipeline/apply_fall_annotations.py reconstructs each window's time
span, applies annotations/fall_intervals.csv, and adds y_binary:

| Overlap with the manually marked fall interval | y_binary | Treatment |
| --- | ---: | --- |
| At least 0.5 seconds | 1 | Fall |
| Zero | 0 | Non-fall, including time before and after a fall |
| Greater than zero but under 0.5 seconds | -1 | Ambiguous and excluded |

All windows from non-fall recordings receive 0. The threshold is 0.5 seconds
of overlap, not 50% of the window. These labels provide offline supervision;
they are unavailable during live inference.

## Reproduce the baseline input

Run from the repository root. These files already exist, so these commands
write them again. Use a separate output directory for a new experiment.

    python preprocessing/pipeline/preprocess_pipeline_v1.py --data dataset_opi --out preprocessing/processed/now_opi_15win_025_150 --k 12
    python preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/now_opi_15win_025_150/shared_filtered/filtered_windows.npz --annotations preprocessing/annotations/fall_intervals.csv --data-root dataset_opi --output preprocessing/processed/now_opi_15win_025_150/manual_labels/filtered_windows.npz --window-sec 1.5 --stride-sec 0.25 --min-fall-overlap-sec 0.5

Pass --window-sec 1.5 explicitly because the annotation script defaults to
2.0 seconds. The raw dataset and processed file must retain the same sorted
trial ordering because annotation reconstructs trial_id from activity
directories and CSV filenames.

## Existing ML evidence

The fixed-split experiment groups by trial, uses an approximately 70/15/15
train/validation/test split with split seed 42, and trains fresh models with
seeds 42, 12345, and 2026. Positive-class loss weight is calculated from the
training windows. The probability threshold is 0.5 and augmentation is off.

| Evaluation | Accuracy | Fall precision | Fall recall | Fall F1 |
| --- | ---: | ---: | ---: | ---: |
| Fixed test, mean across 3 seeds (174 windows) | 0.830 | 0.612 | 0.930 | 0.735 |
| Paired five-fold, seed mean within fold then fold mean | 0.817 | 0.648 | 0.734 | 0.668 |

The paired five-fold mean trial-event fall F1 is 0.743. Its trial-event rule
uses the maximum probability in each four-second trial, so it does not measure
false alarms during continuous operation. The fixed test set has already
informed the 1.5-second decision; an independent final assessment needs new
held-out data.

## CNN–GRU feature-selection comparison

run_comparison.py now evaluates the six feature methods directly with the real
CNN–GRU and adds the unchanged 56-channel representation as a seventh
baseline. It does not use quick_check.py or logistic regression as an
evaluation model.

The seven representations are:

| Name | Operation | Model channels |
| --- | --- | ---: |
| all_56_channels | No selector; current reference | 56 |
| pca | PCA extraction | k |
| ica | ICA extraction | k |
| manual_variance | Highest-variance original channels | k |
| mutual_information | Channels ranked by fall-label mutual information | k |
| rfe | Recursive channel elimination | k |
| random_forest | Channels ranked by forest importance | k |

RFE internally uses logistic regression to rank channels because that is the
selector's elimination estimator. It does not produce comparison scores.
Every accuracy, precision, recall, F1, and confusion count reported by
run_comparison.py comes from the CNN–GRU.

### Fair evaluation flow

For every outer fold, the script:

1. Removes y_binary = -1 windows.
2. Labels an entire trial as fall for stratification when any retained window
   in that trial has y_binary = 1.
3. Uses the same held-out trials for all seven representations.
4. Splits the remaining trials into inner training and validation groups.
5. Fits the selector on inner-training windows only.
6. Transforms training, validation, and outer-test windows with that fitted
   selector.
7. Fits StandardScaler on transformed inner-training samples only.
8. Trains a fresh CNN–GRU for every requested training seed. The first
   convolution's input-channel count is changed to 56 for the baseline or k
   for a selected representation; the remaining architecture is unchanged.
9. Selects the best epoch using inner-validation loss and reports metrics on
   the untouched outer test fold.

The default command compares 7 representations × 5 folds × 3 seeds, which
trains 105 CNN–GRU models. Start with the validation-only command:

    python preprocessing/run_comparison.py --check-only

Run the full paired comparison:

    python preprocessing/run_comparison.py

The defaults use the established manual-label file, k=12, split seed 42,
training seeds 42/12345/2026, 30 epochs, batch size 64, AdamW settings from
ml_model/config.py, and threshold 0.5. Results are saved under
preprocessing/comparison_results/cnn_gru_feature_comparison_<timestamp>.json.

For a smoke test that exercises training without claiming a result:

    python preprocessing/run_comparison.py --methods all_56_channels pca --folds 2 --training-seeds 42 --epochs 1 --out preprocessing/comparison_results/smoke_test.json

To supply another manually labeled candidate:

    python preprocessing/run_comparison.py --data preprocessing/processed/CANDIDATE/manual_labels/filtered_windows.npz

The result file records the input path, arguments, paired trial assignments,
selected raw channel indices where applicable, selector time, model parameter
count, every fold/seed result, and two summaries. Use fold_mean_summary for
the main comparison: it first averages training seeds inside each fold and
then reports mean and variation across held-out folds.

The 56-channel baseline has a larger first convolution than k=12 methods, so
the comparison includes the real accuracy/runtime/model-size tradeoff rather
than pretending every representation has the same parameter count.

## Optional causal Hampel experiment — 2026-10-08

The pipeline now has a modular Hampel stage between causal EMA DC removal and
the Butterworth filter. It is disabled unless `--hampel` is passed, so the
established baseline behavior remains the default. The implementation uses
only observed past samples: at sample `t`, its reference is
`[t-window, t)`. It therefore has zero look-ahead delay and can be reproduced
on the Orange Pi by retaining a short history per channel.

The first controlled setting used a 7-sample history and 3.5 scaled-MAD
threshold. Reproduce both candidates from the repository root:

    python preprocessing/pipeline/preprocess_pipeline_v1.py --data dataset_opi --out preprocessing/processed/opi_15win_hampel_off_20261008 --k 12
    python preprocessing/pipeline/preprocess_pipeline_v1.py --data dataset_opi --out preprocessing/processed/opi_15win_hampel_w7_n35_causal_20261008 --k 12 --hampel --hampel-window 7 --hampel-n-sigma 3.5 --fall-annotations preprocessing/annotations/fall_intervals.csv

Apply the same labels to each candidate:

    python preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/opi_15win_hampel_off_20261008/shared_filtered/filtered_windows.npz --annotations preprocessing/annotations/fall_intervals.csv --data-root dataset_opi --output preprocessing/processed/opi_15win_hampel_off_20261008/manual_labels/filtered_windows.npz --window-sec 1.5 --stride-sec 0.25 --min-fall-overlap-sec 0.5
    python preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/opi_15win_hampel_w7_n35_causal_20261008/shared_filtered/filtered_windows.npz --annotations preprocessing/annotations/fall_intervals.csv --data-root dataset_opi --output preprocessing/processed/opi_15win_hampel_w7_n35_causal_20261008/manual_labels/filtered_windows.npz --window-sec 1.5 --stride-sec 0.25 --min-fall-overlap-sec 0.5

Run the paired preliminary model screen:

    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_hampel_off_20261008/manual_labels/filtered_windows.npz --methods all_56_channels --folds 2 --training-seeds 42 --epochs 30 --out preprocessing/comparison_results/hampel_off_w7_n35_paired_2fold_seed42_20261008.json
    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_hampel_w7_n35_causal_20261008/manual_labels/filtered_windows.npz --methods all_56_channels --folds 2 --training-seeds 42 --epochs 30 --out preprocessing/comparison_results/hampel_on_w7_n35_paired_2fold_seed42_20261008.json

The setting failed the fall-preservation gate. It changed 11.813% of cells;
median/minimum annotated-fall energy retention was 93.39%/62.65%, and 26 of
40 falls retained under 95%. In the two-fold, one-seed CNN–GRU screen, Hampel
reduced false positives but raised false negatives from 72 to 102 and lowered
window fall recall from 0.742 to 0.636. Keep Hampel off and do not promote this
setting to the full five-fold, three-seed run. See
`comparison_results/hampel_w7_n35_preliminary_report_20261008.md` for the full
table and exact artifact paths.

Inspect any candidate on an actual recording before training:

    python preprocessing/pipeline/inspect_hampel.py --file dataset_opi/fall_forward/csi_fall_forward_001_144042.csv --hampel-window 7 --hampel-n-sigma 3.5 --out preprocessing/diagnostics/hampel_candidate.png

The on-candidate directory records aggregate and per-trial changes in
`diagnostics/hampel_diagnostics.json` and `.csv`. Removing `--hampel` fully
bypasses the stage; `pipeline/hampel.py` and `pipeline/inspect_hampel.py` are
independent modules and do not alter the default path.

## Experiment priority

Keep the raw trials, manual overlap rule, 1.5-second window, 0.25-second
stride, 150 samples, folds, CNN–GRU settings, and seeds fixed while changing
one preprocessing decision.

1. Run and inspect the new CNN–GRU feature comparison.
2. Keep Hampel disabled: the 7-sample/3.5-MAD candidate failed the trace and
   fall-recall screen documented above.
3. With Hampel disabled, compare Butterworth cutoffs 10/15/20 Hz.
4. Re-run the seven-representation CNN–GRU comparison on the chosen filtered
   signal.
5. Sweep k only if a reduced representation beats the 56-channel reference.
6. Test packet-gap robustness after the main choices settle and before live
   deployment.

Use accuracy, fall precision, fall recall, fall F1, confusion counts, fold
variation, fall-subtype errors, training/inference cost, and model size.
Overlapping windows from one trial must always stay in one data partition.

## File map

| File or directory | Purpose |
| --- | --- |
| pipeline/preprocess_pipeline_v1.py | Raw trials to filtered windows and legacy PCA artifact |
| pipeline/apply_fall_annotations.py | Manual intervals to per-window y_binary |
| pipeline/inspect_trial.py | Visual inspection of signal-processing stages |
| pipeline/hampel.py | Optional past-only Hampel operation and preservation metrics |
| pipeline/inspect_hampel.py | Hampel off/on fall-trace plots and JSON report |
| run_comparison.py | Paired grouped CNN–GRU comparison |
| feature_selection/config.py | Shared k, currently 12 |
| feature_selection/p1_methods/ | MI, RFE, and Random Forest selectors |
| feature_selection/p2_methods/ | PCA, ICA, and manual-variance selectors |
| comparison_results/ | Saved feature comparison JSON files |

## Live Orange Pi handoff

The live implementation must carry EMA and Butterworth state across incoming
samples and read windows from an already-filtered ring buffer. Resetting
filters for every 0.25-second window creates a training/inference mismatch.
Verify channel order, interpolation, packet-gap handling, warm-up, scaling,
and numerical agreement with the offline pipeline. Preprocessing plus
inference must finish comfortably inside the 0.25-second stride. The ML
engineer owns the external alarm rule and its event detection, delay, and
false alarms per hour.

See ../Testing_workflow.md for streaming requirements and
../ml_model/README.md for model and five-fold evaluation details.
