# Butterworth cutoff comparison

Generated only after verifying that preprocessing invariants, model settings, and grouped fold assignments match across candidates.

## Window-level held-out results

| Cutoff | Accuracy | Fall precision | Fall recall | Fall F1 | Recall fold SD | F1 fold SD | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 Hz | 0.853 | 0.694 | 0.785 | 0.720 | 0.161 | 0.070 | 316 | 182 |
| 15 Hz | 0.806 | 0.622 | 0.756 | 0.664 | 0.134 | 0.096 | 449 | 205 |
| 20 Hz | 0.817 | 0.648 | 0.734 | 0.668 | 0.129 | 0.064 | 397 | 223 |

## Trial-event held-out results

| Cutoff | Accuracy | Fall precision | Fall recall | Fall F1 | Recall fold SD | F1 fold SD | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 Hz | 0.794 | 0.674 | 0.917 | 0.765 | 0.164 | 0.092 | 58 | 10 |
| 15 Hz | 0.739 | 0.608 | 0.942 | 0.730 | 0.130 | 0.064 | 79 | 7 |
| 20 Hz | 0.767 | 0.636 | 0.925 | 0.743 | 0.168 | 0.071 | 68 | 9 |

## Fold-by-fold fall recall and F1

| Cutoff | Fold 1 recall / F1 | Fold 2 recall / F1 | Fold 3 recall / F1 | Fold 4 recall / F1 | Fold 5 recall / F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 Hz | 0.809 / 0.652 | 0.921 / 0.770 | 0.520 / 0.636 | 0.772 / 0.764 | 0.904 / 0.779 |
| 15 Hz | 0.815 / 0.642 | 0.927 / 0.787 | 0.561 / 0.649 | 0.744 / 0.717 | 0.731 / 0.528 |
| 20 Hz | 0.710 / 0.602 | 0.861 / 0.708 | 0.526 / 0.643 | 0.767 / 0.760 | 0.808 / 0.628 |

## Fall-transient preservation versus 20 Hz

| Cutoff | Median event energy | Minimum event energy | Median peak | Minimum peak | Median correlation | Max peak shift |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 Hz | 94.20% | 85.70% | 98.35% | 67.65% | 0.8721 | 0.4620 s |
| 15 Hz | 97.77% | 93.46% | 99.42% | 79.17% | 0.9650 | 0.2310 s |
| 20 Hz | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 | 0.0000 s |

## Trial-event behavior by activity

Each held-out trial appears once per training seed. Fall rows show recall; non-fall rows show the trial false-alarm rate.

| Cutoff | Activity | True label | Evaluations | Rate | Errors |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10 Hz | bend | 0 | 30 | 0.700 | 21 |
| 10 Hz | fall_backward | 1 | 30 | 0.867 | 4 |
| 10 Hz | fall_forward | 1 | 30 | 1.000 | 0 |
| 10 Hz | fall_sideways | 1 | 30 | 1.000 | 0 |
| 10 Hz | fall_sitting | 1 | 30 | 0.800 | 6 |
| 10 Hz | sit_down | 0 | 30 | 0.167 | 5 |
| 10 Hz | sit_stand | 0 | 30 | 0.033 | 1 |
| 10 Hz | squat_down | 0 | 30 | 0.167 | 5 |
| 10 Hz | squat_stand | 0 | 30 | 0.100 | 3 |
| 10 Hz | static | 0 | 30 | 0.067 | 2 |
| 10 Hz | walk | 0 | 30 | 0.700 | 21 |
| 15 Hz | bend | 0 | 30 | 0.733 | 22 |
| 15 Hz | fall_backward | 1 | 30 | 0.967 | 1 |
| 15 Hz | fall_forward | 1 | 30 | 1.000 | 0 |
| 15 Hz | fall_sideways | 1 | 30 | 1.000 | 0 |
| 15 Hz | fall_sitting | 1 | 30 | 0.800 | 6 |
| 15 Hz | sit_down | 0 | 30 | 0.300 | 9 |
| 15 Hz | sit_stand | 0 | 30 | 0.067 | 2 |
| 15 Hz | squat_down | 0 | 30 | 0.233 | 7 |
| 15 Hz | squat_stand | 0 | 30 | 0.233 | 7 |
| 15 Hz | static | 0 | 30 | 0.333 | 10 |
| 15 Hz | walk | 0 | 30 | 0.733 | 22 |
| 20 Hz | bend | 0 | 30 | 0.700 | 21 |
| 20 Hz | fall_backward | 1 | 30 | 0.900 | 3 |
| 20 Hz | fall_forward | 1 | 30 | 1.000 | 0 |
| 20 Hz | fall_sideways | 1 | 30 | 1.000 | 0 |
| 20 Hz | fall_sitting | 1 | 30 | 0.800 | 6 |
| 20 Hz | sit_down | 0 | 30 | 0.233 | 7 |
| 20 Hz | sit_stand | 0 | 30 | 0.033 | 1 |
| 20 Hz | squat_down | 0 | 30 | 0.167 | 5 |
| 20 Hz | squat_stand | 0 | 30 | 0.200 | 6 |
| 20 Hz | static | 0 | 30 | 0.200 | 6 |
| 20 Hz | walk | 0 | 30 | 0.733 | 22 |

## Selection rule

Prefer the lowest cutoff that preserves fall transients, does not materially increase false negatives, and performs consistently in each held-out fold. Do not select from mean F1 alone. A small mean gain accompanied by larger fold variation is inconclusive.
