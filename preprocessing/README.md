# Preprocessing — WiFi CSI fall detection

This directory turns NanoESP32-C6 CSI recordings into filtered windows and
manual per-window labels for the CNN–GRU. The current reference is the Orange
Pi dataset with 1.5-second windows and all 56 amplitude channels.

## Established baseline — 2026-10-08

| Item | Traceable reference |
| --- | --- |
| Raw recordings | dataset_opi/<activity>/*.csv (nominal 4-second trials) |
| Processing implementation | pipeline/preprocess_pipeline_v1.py |
| Saved processing record | processed/opi_15win_cutoff10/manifest.json |
| Before manual labels | processed/opi_15win_cutoff10/shared_filtered/filtered_windows.npz |
| Fall intervals | annotations/fall_intervals.csv (40 fall recordings) |
| Current ML input | processed/opi_15win_cutoff10/manual_labels/filtered_windows.npz |
| Cutoff decision report | cutoff_experiments/opi_15win_10_15_20/final_report.md |
| Current five-fold result | cutoff_experiments/opi_15win_10_15_20/model_cutoff10.json |
| Historical 20 Hz comparison | cutoff_experiments/opi_15win_10_15_20/model_cutoff20.json |

The saved manifest contains 1,210 filtered windows shaped [150, 56], from 110
trials and 11 activity classes. Each trial contributes 11 windows. Manual
labeling marks 83 boundary windows ambiguous, leaving 1,127 usable windows.
The pipeline also writes a legacy [150, 12] PCA file named windows.npz. That
file is not the current CNN–GRU input.

The manifest records commit f36d71af60c12cee0adf168b2e78f73ab84cc2f1 and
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
4. Apply a causal fourth-order Butterworth low-pass filter at 10 Hz. The
   baseline does not apply a Hampel filter.
5. Keep every complete 1.5-second sliding window at a 0.25-second stride,
   resampled to 150 samples × 56 channels. No active-phase selection is used.
6. Save X, activity label y, and trial_id in shared_filtered.

The pipeline's separate PCA and scaler output is fitted on the entire dataset.
Using it during evaluation would leak held-out data. The current ML path reads
the 56-channel manual-label file and fits StandardScaler on training data only.

The window duration, stride, and sample count are constants in
pipeline/preprocess_pipeline_v1.py. The Butterworth cutoff defaults to 10 Hz
and can be changed with `--butter-cutoff-hz`; the selected value is written to
the output manifest.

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

    python preprocessing/pipeline/preprocess_pipeline_v1.py --data dataset_opi --out preprocessing/processed/opi_15win_cutoff10 --k 12 --butter-cutoff-hz 10
    python preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/opi_15win_cutoff10/shared_filtered/filtered_windows.npz --annotations preprocessing/annotations/fall_intervals.csv --data-root dataset_opi --output preprocessing/processed/opi_15win_cutoff10/manual_labels/filtered_windows.npz --window-sec 1.5 --stride-sec 0.25 --min-fall-overlap-sec 0.5

The annotation defaults now point to this 1.5-second, 10 Hz baseline. Passing
the paths and timing explicitly remains preferable for an auditable command.
The raw dataset and processed file must retain the same sorted trial ordering
because annotation reconstructs trial_id from activity directories and CSV
filenames.

## Existing ML evidence

The selected 10 Hz result uses five paired outer folds grouped by trial. Each
fold has an inner grouped validation split, and trains fresh models with seeds
42, 12345, and 2026. Positive-class loss weight and StandardScaler are fitted
from training windows only. The probability threshold is 0.5 and augmentation
is off. The 20 Hz row is the directly paired historical baseline.

| Evaluation | Accuracy | Fall precision | Fall recall | Fall F1 |
| --- | ---: | ---: | ---: | ---: |
| Selected 10 Hz, seed mean within fold then five-fold mean | 0.853 | 0.694 | 0.785 | 0.720 |
| Historical 20 Hz, same folds and seeds | 0.817 | 0.648 | 0.734 | 0.668 |

The selected 10 Hz mean trial-event fall F1 is 0.765. Its trial-event rule
uses the maximum probability in each four-second trial, so it does not measure
false alarms during continuous operation. This OPI dataset has informed the
cutoff choice; an independent final assessment needs new held-out data.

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

## Butterworth 10/15/20 Hz experiment

**Decision recorded 2026-10-08:** use 10 Hz. It produced the strongest paired
window metrics and best trial-event F1 while remaining reasonably consistent
across held-out folds. Keep the 15 and 20 Hz artifacts as decision evidence.

This is a paired preprocessing experiment. Generate all three candidates from
the same raw OPI data with the current pipeline, including a fresh 20 Hz
candidate. Only `--butter-cutoff-hz` changes. The fourth-order causal filter,
EMA, 1.5-second window, 0.25-second stride, 150 samples, 56-channel model
input, labels, folds, seeds, and CNN–GRU settings remain fixed.

### 1. Generate three separate filtered datasets

Run from the repository root:

    python preprocessing/pipeline/preprocess_pipeline_v1.py --data dataset_opi --out preprocessing/processed/opi_15win_cutoff10 --k 12 --butter-cutoff-hz 10
    python preprocessing/pipeline/preprocess_pipeline_v1.py --data dataset_opi --out preprocessing/processed/opi_15win_cutoff15 --k 12 --butter-cutoff-hz 15
    python preprocessing/pipeline/preprocess_pipeline_v1.py --data dataset_opi --out preprocessing/processed/opi_15win_cutoff20 --k 12 --butter-cutoff-hz 20

Confirm each `manifest.json` records the requested `butter_cutoff_hz`, filter
order 4, 1.5-second window, 0.25-second stride, the same window count, shape,
and class counts. Keep the manifests with their datasets.

### 2. Reapply identical manual labels

    python preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/opi_15win_cutoff10/shared_filtered/filtered_windows.npz --annotations preprocessing/annotations/fall_intervals.csv --data-root dataset_opi --output preprocessing/processed/opi_15win_cutoff10/manual_labels/filtered_windows.npz --window-sec 1.5 --stride-sec 0.25 --min-fall-overlap-sec 0.5
    python preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/opi_15win_cutoff15/shared_filtered/filtered_windows.npz --annotations preprocessing/annotations/fall_intervals.csv --data-root dataset_opi --output preprocessing/processed/opi_15win_cutoff15/manual_labels/filtered_windows.npz --window-sec 1.5 --stride-sec 0.25 --min-fall-overlap-sec 0.5
    python preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/opi_15win_cutoff20/shared_filtered/filtered_windows.npz --annotations preprocessing/annotations/fall_intervals.csv --data-root dataset_opi --output preprocessing/processed/opi_15win_cutoff20/manual_labels/filtered_windows.npz --window-sec 1.5 --stride-sec 0.25 --min-fall-overlap-sec 0.5

Each command should report the same counts: total windows, positive fall
windows, negative windows, ambiguous windows, and zero-overlap windows from
fall recordings. A difference means the candidates are not paired correctly.

### 3. Record fall-transient preservation

    python preprocessing/pipeline/analyze_butterworth_cutoffs.py --data-root dataset_opi --annotations preprocessing/annotations/fall_intervals.csv --cutoffs 10 15 20 --baseline-cutoff 20 --out preprocessing/cutoff_experiments/opi_15win_10_15_20 --plots

This creates `signal_preservation.json`, a per-trial CSV, and one plot for each
of the 40 annotated fall recordings. It records event energy, peak RMS,
contrast, correlation with 20 Hz, normalized error, and peak-time shift. Check
the minimum and individual trials as well as the median. Reject a cutoff that
visibly flattens or shifts important fall structure even when its average
retention looks acceptable.

### 4. Validate folds before training

    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_cutoff10/manual_labels/filtered_windows.npz --methods all_56_channels --folds 5 --training-seeds 42 12345 2026 --epochs 30 --check-only
    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_cutoff15/manual_labels/filtered_windows.npz --methods all_56_channels --folds 5 --training-seeds 42 12345 2026 --epochs 30 --check-only
    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_cutoff20/manual_labels/filtered_windows.npz --methods all_56_channels --folds 5 --training-seeds 42 12345 2026 --epochs 30 --check-only

The printed train/validation/test trial counts and fall/non-fall test counts
must match. The final summarizer also checks the exact trial assignments.

### 5. Run the paired CNN–GRU evaluation

    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_cutoff10/manual_labels/filtered_windows.npz --methods all_56_channels --folds 5 --training-seeds 42 12345 2026 --epochs 30 --out preprocessing/cutoff_experiments/opi_15win_10_15_20/model_cutoff10.json
    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_cutoff15/manual_labels/filtered_windows.npz --methods all_56_channels --folds 5 --training-seeds 42 12345 2026 --epochs 30 --out preprocessing/cutoff_experiments/opi_15win_10_15_20/model_cutoff15.json
    python preprocessing/run_comparison.py --data preprocessing/processed/opi_15win_cutoff20/manual_labels/filtered_windows.npz --methods all_56_channels --folds 5 --training-seeds 42 12345 2026 --epochs 30 --out preprocessing/cutoff_experiments/opi_15win_10_15_20/model_cutoff20.json

These commands train 15 models per cutoff: five held-out folds times three
training seeds. Run all three with the same machine and software environment.

### 6. Verify and create the final report

    python preprocessing/summarize_cutoff_experiment.py --result 10=preprocessing/cutoff_experiments/opi_15win_10_15_20/model_cutoff10.json --result 15=preprocessing/cutoff_experiments/opi_15win_10_15_20/model_cutoff15.json --result 20=preprocessing/cutoff_experiments/opi_15win_10_15_20/model_cutoff20.json --manifest 10=preprocessing/processed/opi_15win_cutoff10/manifest.json --manifest 15=preprocessing/processed/opi_15win_cutoff15/manifest.json --manifest 20=preprocessing/processed/opi_15win_cutoff20/manifest.json --signal-report preprocessing/cutoff_experiments/opi_15win_10_15_20/signal_preservation.json --out-json preprocessing/cutoff_experiments/opi_15win_10_15_20/final_comparison.json --out-markdown preprocessing/cutoff_experiments/opi_15win_10_15_20/final_report.md

The summarizer refuses to compare results if preprocessing invariants, model
settings, data counts, or grouped fold assignments differ. Its report includes
accuracy, fall precision, fall recall, fall F1, FP/FN counts, variation across
folds, every fold's recall/F1, trial-event metrics, fall-subtype recall,
non-fall activity false-alarm rates, and signal preservation. Each model JSON
also retains the source, maximum probability, and decision for every held-out
trial and training seed.

Use this decision order:

1. Reject any cutoff that damages important fall traces.
2. Reject any cutoff that materially increases false negatives or consistently
   lowers fall recall across held-out folds.
3. Compare F1, precision, false positives, and trial-event behavior among the
   remaining candidates.
4. Inspect fold variation. A small mean improvement with a worse fold or much
   larger variation is inconclusive.
5. Prefer the lowest acceptable cutoff only when its evidence is consistent.
   This rule selected 10 Hz. All three settings have essentially the same
   deployment compute cost because filter order is fixed.

## Experiment priority

Keep the raw trials, manual overlap rule, 1.5-second window, 0.25-second
stride, 150 samples, folds, CNN–GRU settings, and seeds fixed while changing
one preprocessing decision.

1. Run and inspect the new CNN–GRU feature comparison.
2. Keep Hampel out of the current pipeline; its experiment is closed.
3. Use the selected 10 Hz Butterworth cutoff in subsequent experiments.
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
| pipeline/analyze_butterworth_cutoffs.py | Fall-transient metrics and plots for cutoff candidates |
| run_comparison.py | Paired grouped CNN–GRU comparison |
| feature_selection/config.py | Shared k, currently 12 |
| feature_selection/p1_methods/ | MI, RFE, and Random Forest selectors |
| feature_selection/p2_methods/ | PCA, ICA, and manual-variance selectors |
| comparison_results/ | Saved feature comparison JSON files |
| summarize_cutoff_experiment.py | Validate paired cutoff runs and produce the final report |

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
