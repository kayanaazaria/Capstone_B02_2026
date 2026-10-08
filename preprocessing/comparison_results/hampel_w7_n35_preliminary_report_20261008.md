# Causal Hampel off/on preliminary report — 2026-10-08

## Controlled change

Both candidates use the same OPI recordings, manual fall intervals, 1.5-second
windows, 0.25-second stride, 150 samples, all 56 channels, 20 Hz causal
Butterworth filter, fold assignments, CNN–GRU, and seed 42. The only signal
change is a causal Hampel stage after EMA DC removal and before Butterworth:

- off: no Hampel operation;
- on: seven observed past samples, threshold 3.5 scaled MAD, current and
  future samples excluded, and zero look-ahead samples.

The model screen uses two grouped outer folds and 30 epochs. It is a quick
screen, not the final five-fold, three-seed estimate.

## Signal-preservation result

The on candidate replaced 266,980 of 2,259,600 signal cells across 110 trials,
or 11.813%. Across the 40 manually annotated fall intervals:

- median fall-event energy retained: 93.39%;
- minimum fall-event energy retained: 62.65%;
- 2/40 falls retained under 80% of event energy;
- 12/40 retained under 90%;
- 26/40 retained under 95%;
- median/minimum event contrast retained: 110.90% / 91.99%.

The worst trace is
`fall_forward/csi_fall_forward_001_144042.csv`. Its fall interval retained
62.65% of event energy. The saved plot visibly shows the largest aggregate
motion spike being reduced. Worst-per-subtype plots and JSON reports are in
`processed/opi_15win_hampel_w7_n35_causal_20261008/diagnostics/fall_trace_plots/`.

## Preliminary held-out CNN–GRU result

### Window metrics

| Candidate | Accuracy | Fall precision | Fall recall | Fall F1 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hampel off | 0.732 | 0.484 | 0.742 | 0.584 | 230 | 72 |
| Hampel on | 0.800 | 0.588 | 0.636 | 0.609 | 123 | 102 |
| On minus off | +0.068 | +0.104 | -0.107 | +0.025 | -107 | +30 |

### Trial-event metrics

| Candidate | Accuracy | Fall precision | Fall recall | Fall F1 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hampel off | 0.636 | 0.503 | 0.900 | 0.644 | 36 | 4 |
| Hampel on | 0.745 | 0.610 | 0.850 | 0.708 | 22 | 6 |

## Decision

Reject this 7-sample/3.5-MAD setting. It lowers false positives and raises
accuracy, precision, and F1 in the small screen, but fall recall falls by
10.7 percentage points at window level and by 5 points at trial-event level.
It also removes 37.35% of the energy from the worst annotated fall. For a fall
detector intended for live use, the extra false negatives and visible removal
of a real fall transient outweigh the preliminary precision gain.

Do not spend the full five-fold, three-seed budget on this setting. Keep the
baseline with Hampel disabled. If another Hampel setting is tested, require a
much lower replacement rate and trace preservation before CNN–GRU training.

## Exact evidence

- Hampel diagnostics:
  `processed/opi_15win_hampel_w7_n35_causal_20261008/diagnostics/hampel_diagnostics.json`
- Per-trial table:
  `processed/opi_15win_hampel_w7_n35_causal_20261008/diagnostics/hampel_diagnostics.csv`
- Hampel-off CNN–GRU:
  `comparison_results/hampel_off_w7_n35_paired_2fold_seed42_20261008.json`
- Hampel-on CNN–GRU:
  `comparison_results/hampel_on_w7_n35_paired_2fold_seed42_20261008.json`
