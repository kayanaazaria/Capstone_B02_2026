# CNN–GRU experiments

## Current training baseline — 2026-10-08

Current training commands read
`preprocessing/processed/opi_15win_cutoff10/manual_labels/filtered_windows.npz`.
The locked preprocessing uses a causal fourth-order 10 Hz Butterworth filter,
1.5-second windows, 0.25-second stride, 150 samples, all 56 channels, and the
manual 0.5-second overlap label rule. `config.py` records the same cutoff and
uses `cutoff10` in new experiment names.
Before splitting, `split_v1.py` verifies the neighboring preprocessing
manifest matches the configured cutoff, filter order, EMA, window, stride,
and input shape. A mismatched or missing manifest stops training.

The paired five-fold, three-seed cutoff experiment reported window accuracy
0.853, fall precision 0.694, fall recall 0.785, and fall F1 0.720. Mean
trial-event fall F1 was 0.765. The traceable report is
`../preprocessing/cutoff_experiments/opi_15win_10_15_20/final_report.md`.
The older window-duration experiments below used the former 20 Hz pipeline
and remain historical evidence for choosing 1.5 seconds.

## Frozen lab model on new room trials

After creating each session's `manual_labels/filtered_windows.npz`, run this
from the repository root. This evaluates the existing lab seed-2026 model; it
does not train, refit the scaler, or change the threshold. The deployment
artifact contains the lab-trained weights and its training-only scaler.

```powershell
python -m ml_model.evaluate_external_sessions --session corridor person_m preprocessing/processed/corridor_m_15win_cutoff10/manual_labels/filtered_windows.npz --session office_room person_f preprocessing/processed/office_f_15win_cutoff10/manual_labels/filtered_windows.npz --session office_room person_m preprocessing/processed/office_m_15win_cutoff10/manual_labels/filtered_windows.npz --model live_continuous/artifacts/cutoff10/seed_2026 --output ml_model/external_evaluations/lab_seed2026_new_rooms_20261016
```

`report.json` gives TP, FN, FP, TN, accuracy, fall precision, recall, and F1
for each room/person and overall. Each session also gets a
`window_predictions.csv` with the raw probability, true label, trial source,
and time span. Windows labeled `-1` are predicted but excluded from metrics.
The report separately counts fall trials detected by at least one positive
window and non-fall trials with any false alarm. These are isolated-trial
results; overlapping windows are correlated, and this test does not measure
continuous false alarms per hour.

## Train on two rooms; test on one unseen room

`train_multiroom.py` uses the same 56-channel CNN-GRU, 10 Hz preprocessing,
1.5 s window, 0.25 s stride, and 0.5 s manual overlap rule. Supply each
session once. The lab input below is the original `dataset_opi` preprocessing
output; the copy in `data_sessions/lab_n207` must not be added as a second
session. PowerShell commands from the repository root:

```powershell
$sessions = @(
  '--session', 'lab_n207', 'person_m', 'preprocessing/processed/opi_15win_cutoff10/manual_labels/filtered_windows.npz',
  '--session', 'corridor', 'person_m', 'preprocessing/processed/corridor_m_15win_cutoff10/manual_labels/filtered_windows.npz',
  '--session', 'office_room', 'person_f', 'preprocessing/processed/office_f_15win_cutoff10/manual_labels/filtered_windows.npz',
  '--session', 'office_room', 'person_m', 'preprocessing/processed/office_m_15win_cutoff10/manual_labels/filtered_windows.npz'
)
python ml_model/train_multiroom.py @sessions --train-room lab_n207 --train-room corridor --test-room office_room --output ml_model/multiroom_experiments/train_lab_corridor_test_office --check-only
python ml_model/train_multiroom.py @sessions --train-room lab_n207 --train-room corridor --test-room office_room --output ml_model/multiroom_experiments/train_lab_corridor_test_office
```

Change only the `--train-room`, `--test-room`, and unique `--output` arguments
to rotate the held-out room:

| Test room | Training rooms | Output example |
| --- | --- | --- |
| `office_room` (both people) | `lab_n207`, `corridor` | `train_lab_corridor_test_office` |
| `corridor` | `lab_n207`, `office_room` | `train_lab_office_test_corridor` |
| `lab_n207` | `corridor`, `office_room` | `train_corridor_office_test_lab` |

Always run `--check-only` first. It checks the input files and prints each
room/person trial split without training or creating the output directory.
The full command trains seeds 42, 12345, and 2026 for 30 epochs each.
Use `--seeds 2026` for a quick one-seed pilot, but do not compare its single
result with a three-seed experiment as if they had equal support.

The test room is never used for model fitting, scaler fitting, or best-epoch
selection. Training and validation use disjoint whole trials from every
training session. The shared `v1_scaler.joblib` is fitted on training windows
only. The chosen threshold stays at 0.5 unless explicitly set in advance.
Each seed saves `best_model.pt`, `training_log.csv`, `config.json`,
`heldout_predictions.csv`, and `heldout_report.json`; the experiment root saves
`split_assignments.csv` and `report.json`. The report records the seed selected
by **training-room validation loss**, separate from held-out results. It reports
window and trial counts per held-out person. Results on isolated trials still
do not measure live alarms per hour; replay the eventual candidate on the
continuous recordings before deployment.

## Window comparison: 1.5 s versus 2.0 s

**Decision:** use the 1.5 s window as the current leading configuration for
the OPi data. The two saved experiments used the same architecture, training
settings, three seeds, stride, and manual fall-label rule. Their main difference
was the input window duration and number of samples.

| Saved experiment setting | 1.5 s | 2.0 s |
| --- | --- | --- |
| Input | `preprocessing/processed/now_opi_15win_025_150/manual_labels/filtered_windows.npz` | `preprocessing/processed/now_opi_2win_025_200/manual_labels/filtered_windows.npz` |
| Window / stride | 1.5 s / 0.25 s | 2.0 s / 0.25 s |
| Samples / CSI channels per window | 150 / 56 | 200 / 56 |
| Ambiguous windows excluded | 83 | 69 |
| Usable windows in five-fold comparison | 1,127 | 921 |
| Training `pos_weight` in the saved seed-42 fixed split | 3.115 | 2.372 |

The saved settings are in the [1.5 s config](experiments/multi_seed_multi_opi_15win_025_150_overlap05_exp_20261007_113142/seed_42/config.json)
and [2.0 s config](experiments/multi_seed_multi_opi_2win_025_200_overlap05_exp_20261007_111519/seed_42/config.json).
The [five-fold results](cv_experiments/paired_grouped_5fold_multiseed_20261007_193356/results.json)
record the usable and excluded window counts. `config.py` now points to the
selected 1.5-second, 10 Hz input; that does not change what either saved
window-duration experiment used.

### Manual window labels

Both inputs were produced by applying the fall intervals in
`preprocessing/annotations/fall_intervals.csv` to `shared_filtered` windows.
The [annotation code](../preprocessing/pipeline/apply_fall_annotations.py)
keeps the activity label `y` and adds a per-window `y_binary`:

| Overlap between a window and its manually marked fall interval | `y_binary` | Training treatment |
| --- | ---: | --- |
| At least **0.5 seconds** | `1` | Fall |
| Zero | `0` | Non-fall, including windows in a fall recording before/after the fall |
| More than zero but less than 0.5 seconds | `-1` | Ambiguous; excluded before splitting |

The 0.5 threshold is a **duration**, not 50% of either window. All windows
from non-fall recordings receive `0`. The script implements this rule when it
creates `manual_labels/filtered_windows.npz`; changing the text in `config.py`
does not relabel an existing file.

### Shared model and training settings

Both experiments used a two-layer 1D CNN (64 then 128 channels) followed by
one unidirectional GRU layer (64 hidden units) and a 32-unit classifier;
dropout was 0.3. Training used batch size 64, 30 epochs, AdamW with learning
rate 0.001 and weight decay 0.0001, cosine learning-rate scheduling, and no
augmentation. The positive-class weight in `BCEWithLogitsLoss` was computed
from the **training windows** as non-fall count / fall count, so it changes
with the dataset and split. The lowest validation loss selected the checkpoint. A fall
probability of at least 0.5 became a positive window prediction.

The fixed-split multi-seed experiments used a trial-grouped 70% / 15% / 15%
train / validation / test split with split seed 42 and training seeds 42,
12345, and 2026. The paired
five-fold run used those same training seeds in each fold; its outer held-out
trials, inner validation trials, scaler, and class weight were rebuilt for each
fold. The preprocessing snapshot records a 100 Hz target rate, 3 s DC-removal
time constant, fourth-order 20 Hz low-pass filter, no PCA, and no active-phase
selection. The generated preprocessing file is the source of truth for the
actual signal processing.

### Evidence for choosing 1.5 s

The saved [1.5 s test report](experiments/multi_seed_multi_opi_15win_025_150_overlap05_exp_20261007_113142/multi_seed_test_report.json)
and [2.0 s test report](experiments/multi_seed_multi_opi_2win_025_200_overlap05_exp_20261007_111519/multi_seed_test_report.json)
give these means across the three training seeds on each configuration's
fixed held-out test split:

| Window-level test metric | 1.5 s | 2.0 s | Interpretation |
| --- | ---: | ---: | --- |
| Fall recall | 0.930 | 0.845 | Fraction of actual fall windows detected; see `test_summary.fall_recall.mean` (line 158 in each report). |
| Fall F1 | 0.735 | 0.674 | Balance of fall precision and recall; see `test_summary.fall_f1.mean` (line 167). |
| Fall precision | 0.612 | 0.562 | Fraction of predicted-fall windows that were falls; see `test_summary.fall_precision.mean` (line 149). |
| Accuracy | 0.830 | 0.755 | Fraction of all test windows classified correctly; see `test_summary.accuracy.mean` (line 140). |

The reports contain 174 test windows for 1.5 s and 143 for 2.0 s (line 6),
so raw window counts should not be compared without their denominators.
Rewindowing also changes the class balance and therefore the automatically
computed `pos_weight`; this is a comparison of the full 1.5 s and 2.0 s
training pipelines, not an isolated change to tensor length.
Each of the three paired seeds has higher test fall F1 at 1.5 s: inspect
`runs[*].test_metrics.fall_f1` at lines 26, 50, and 74 in both reports.

In the [paired five-fold, three-seed comparison](cv_experiments/paired_grouped_5fold_multiseed_20261007_193356/results.json),
the mean **window fall F1** after averaging seeds within each fold was 0.668
for 1.5 s versus 0.571 for 2.0 s (`fold_mean_summary.window_metrics.fall_f1.mean`,
lines 1845 and 2990). Mean **trial-event fall F1** was 0.743 versus 0.620
(`fold_mean_summary.trial_event_metrics.fall_f1.mean`, lines 1891 and 3035).
These results support 1.5 s across different held-out trial groups as well as
the fixed test split.

The trial-event calculation marks a trial as fall when **any** of its windows
crosses the 0.5 threshold. That produced 68 false-positive non-fall trial
evaluations for 1.5 s and 118 for 2.0 s across 15 fold-and-seed runs (five
folds times three seeds). These are repeated evaluations of trials, not 210
independent recordings. The remaining task is to test a practical alarm rule
that reduces false alarms while preserving fall detection.

## Compare a configuration across training seeds

From the repository root, run:

```powershell
python ml_model/run_multi_seed.py
```

Before running, edit `config.py`:

- `DATA_PATH`: the preprocessed `filtered_windows.npz` to use.
- `PREPROCESSING_CONFIG["target_samples"]` and `MODEL_CONFIG["in_channels"]`:
  match the actual array shape. Also record the correct `window_sec` and
  `stride_sec` for this dataset. These fields describe existing data; changing
  them does **not** regenerate the preprocessing output.
- `EXPERIMENT_PREFIX`: a distinct name for the configuration so its results
  are easy to identify.
- `SPLIT_SEED`: keep fixed while comparing configurations.
- `MULTI_SEED_TRAINING_SEEDS`: use the **same list** for every configuration
  being compared; each entry starts a fresh model.
- `TRAINING_CONFIG` and `MODEL_CONFIG`: change only the parameters that belong
  to the configuration being tested. `TRAINING_SEED` remains the seed for the
  ordinary single-run command `python ml_model/run_experiment.py`.

The runner creates a `multi_seed_...` directory under `ml_model/experiments/`.
Its name keeps it out of the ordinary "latest single experiment" lookup. It splits
trials once and fits the scaler on training windows only. Each `seed_N/`
contains its own `config.json`, `training_log.csv`, `best_model.pt`, and
`validation.json`. The parent directory contains `v1_split.npz`,
`v1_scaler.joblib`, and `multi_seed_summary.json` with per-seed metrics and
their mean and sample standard deviation.

The runner reads **train and validation** arrays only. It chooses each
checkpoint by lowest validation loss and then calculates validation metrics on
that checkpoint. It does not evaluate test windows. The reported unit is a
window, not a whole fall event. For final assessment, use a separate untouched
test evaluation after selecting a configuration. The existing
`run_experiment.py` still performs one split, one training seed, and one test
evaluation.

To evaluate **already trained** seeds on their saved test split, run:

```powershell
python ml_model/evaluate_multi_seed.py --experiment ml_model/experiments/multi_seed_YOUR_RUN
```

Repeat `--experiment` to score multiple configurations in one command. This
does not retrain or choose a winning seed. Each experiment receives a
`multi_seed_test_report.json` with per-seed validation and test metrics and a
test mean and standard deviation. Use these test results to assess the frozen
configurations; choosing new settings in response to them makes this test set
part of configuration development.

## Paired five-fold comparison across training seeds

From the repository root, run:

```powershell
python ml_model/cross_validate.py --folds 5 --split-seed 42 --training-seeds 42 12345 2026
```

The default input is the current 1.5-second, 10 Hz **manual_labels** file. Use
`--check-only` first to validate the data and fold assignments without
training. The default command trains 5 outer folds × 3 training seeds =
**15 new models**. Pass repeated `--dataset NAME=PATH` arguments when a new
paired configuration comparison is required. Existing multi-seed checkpoints
cannot be reused because each fold has a different training set. Each model
chooses its best epoch with an inner trial-grouped validation split before its
outer fold is evaluated.

Results go to `ml_model/cv_experiments/paired_grouped_5fold_multiseed_.../results.json`.
`datasets` contains every fold-and-seed run, a `by_seed` summary across folds,
and a `fold_mean_summary` that first averages seeds within each fold and then
shows the mean and variation across held-out folds. The latter is the clearest
summary for comparing configurations across trial groups. The ordinary
`window_summary` and `trial_event_summary` pool all 15 runs and therefore
combine seed and fold variation.

## Data flow

`split_v1.py` loads `X`, `y`, `trial_id`, and (when available) manual
`y_binary` labels from the chosen `.npz`. A label of `-1` means an ambiguous
window and is excluded. Trials are stratified as fall if any retained window
is positive, then assigned as whole groups to train, validation, or test.
The scaler is fitted on training data, across all training timesteps for each
channel, and applied to all three splits. `train_v1.py` then uses the train
split to fit the CNN–GRU, with fall class loss weight equal to the training
non-fall/fall window ratio. Validation loss selects the best epoch. The
multi-seed runner evaluates that checkpoint at the configured probability
threshold and summarizes the results across seeds.
