# Similarity-Based Labeling of 4 s CSI Recordings: Results

Scope: preprocessing and labeling only. The CNN1D_GRU model is unchanged. Method details are in `SIMILARITY_DESIGN.md`. Every number below was produced by the final run on 2026-10-05 and names the file it comes from. Paths are relative to `preprocessing/similarity_results/`. Dataset: 11 classes x 10 trials = 110 recordings, all of which pass the v1 quality gate (`calibration/thresholds.json` `counts`: static 10, fall 40, ADL 60, NaN 0). With this little data every threshold below is an estimate, not a validated constant (see section 7).

## 1. Problem and approach

v1 cuts each 4 s recording into 11 windows of 1.5 s (stride 0.25 s) and labels all 11 with the folder name. In a fall recording the fall itself takes well under a second, so many windows contain only standing before the fall or lying after it, and those windows look like `static`.

The similarity stage runs on the same filtered signal the windows are cut from, before labeling:

1. Coarse check (the supervisor's idea): split the recording and compute the cosine similarity between the parts. A fall recording should be less similar than a static one.
2. Fine localization: slide a 0.4 s sub-window (hop 0.1 s), find the motion-energy peak and the contiguous fall segment around it, and use similarity to the quiet baseline (0.1–0.6 s) as a confirmation.
3. Relabeling: a fall-trial window keeps the fall label only if it covers at least 60% of the segment and contains the peak. Windows that lie before (prefall) or after (postfall) the segment, with at most 0.1 s overlap (`nonfall_max_overlap_sec`), and ambiguous windows are dropped by default. Static and ADL recordings keep all windows.

Division of labor: the segment timing, and with it the choice of windows, comes from the energy localizer (r_E) in step 2. The cosine checks (the half split from step 1 and the fine s_ref confirmation) validate the recording, set its status and QC flags, and fill the review list. For a fall trial they only decide whether the trial is excluded. Section 5 shows how little the cosine thresholds change on this dataset.

Thresholds are calibrated from the data by `similarity/calibrate_threshold.py` (section 3).

## 2. How cosine similarity is computed on CSI

`cos(u, v) = u·v / (‖u‖ ‖v‖)`, in [−1, 1]. What matters is which vectors `u` and `v` are.

Raw amplitudes do not work. CSI amplitudes are all positive and dominated by the static multipath profile of the room, so the cosine measures the room rather than the motion. In `calibration/coarse_similarity_by_class.csv`, the median V0 raw mean-profile cosine (half split) is 0.997–1.000 for every class, and the flattened raw matrix gives 0.926–0.992. Centering both halves by the trial mean gives exactly −1.000 for every class (also in that file). This follows from the math: the two centered half-means always point in opposite directions. So the cosine has to be taken on a centered descriptor of each part.

Chosen descriptor (Vb, `vb_temporal_std`): for a segment S of the filtered signal F (DC-removed, 20 Hz low-pass, as in v1), compute the per-subcarrier temporal standard deviation `σ_k(S) = std_t F[S, k]` (56 values), z-score it across subcarriers, and take the cosine between the two segments:

```
s(P, Q) = cos( z(σ(P)), z(σ(Q)) )
```

σ describes which subcarriers fluctuate and by how much. In a static recording both parts contain only receiver noise with a stable per-subcarrier pattern, so the cosine stays moderately high. Body motion in one part changes that pattern and the cosine drops. Three ways to split the recording are computed: `half` (0–2 s vs 2–4 s, the supervisor's split), `overlap_min` (minimum over 1.5 s | 1.5 s splits centered at 1.5, 2.0, 2.5 s), and `thirds_min`. The decision statistic is `overlap_min` (config `coarse_statistic`).

Variant comparison. AUC is static (negative) vs the 40 falls (positive), score = −similarity, with a 95% bootstrap CI from `calibration/roc_auc.csv`. Medians are from `calibration/coarse_similarity_by_class.csv`.

| Variant | Statistic | AUC static vs fall [95% CI] | Median static | Median all falls |
|---|---|---|---|---|
| V0 raw mean profile | half | 0.5675 [0.3600, 0.7650] | 1.000 | 1.000 |
| V0 raw flattened | half | 0.7750 [0.5550, 0.9450] | 0.992 | 0.986 |
| V0 trial-mean centered | half | 0.3700 [0.2500, 0.5101] | −1.000 | −1.000 |
| Va profile Pearson | half | 0.5550 [0.3599, 0.7450] | 0.952 | 0.938 |
| **Vb temporal std (chosen)** | half | 0.9000 [0.7975, 0.9775] | 0.601 | −0.006 |
| **Vb temporal std (chosen)** | **overlap_min** | **0.9225 [0.8300, 0.9826]** | 0.368 | −0.231 |
| **Vb temporal std (chosen)** | thirds_min | 0.9250 [0.8425, 0.9850] | 0.472 | −0.051 |
| Vb' diff RMS | overlap_min | 0.6725 [0.4800, 0.8400] | 0.496 | 0.361 |
| Vc flattened centered | overlap_min | 0.4525 [0.2550, 0.6525] | −0.061 | −0.087 |
| Vd corr matrix | overlap_min | 0.4825 [0.3324, 0.6351] | 0.647 | 0.676 |
| Ve PC1 | overlap_min | 0.2400 [0.0900, 0.4275] | 0.136 | 0.384 |
| energy log ratio (not a cosine) | half | 0.8225 [0.6350, 0.9600] | 0.084 | 0.376 |

Only Vb separates static from fall well. The CIs are wide because there are only 10 static trials.

The coarse check detects change, not falls. ADLs also score low: the median Vb `overlap_min` is −0.260 for sit_down and −0.247 for walk (`coarse_similarity_by_class.csv`), and the fall vs all-non-fall AUC for Vb `overlap_min` is only 0.591 [0.482, 0.692] (`roc_auc.csv`). So the cosine check is used to validate fall recordings (did the recording change?), to QC static recordings and to triage trials for manual review. It is not a fall detector, and it does not set the fall timing (the energy localizer does, section 4).

## 3. How the threshold was determined

A recording counts as "changed" if `s_coarse < T` (strict). Four candidates were computed for Vb `overlap_min` on the 10 static and 40 fall trials:

- `fixed`: 0.7, the supervisor's value.
- `static_p5`: 5th percentile of the static scores.
- `youden`: the midpoint cut between observed scores that maximizes TPR − FPR.
- `static_mean_k_std`: static mean − 2·std.

Each candidate was also scored with leave-one-trial-out (LOO): the threshold is refit without the held-out trial, and the held-out trial is then classified. The recommendation rule takes the highest LOO TPR among candidates with LOO FPR ≤ 0.10. TPR is the share of falls marked changed. FPR is the share of static recordings marked changed.

Decision statistic, from `calibration/threshold_candidates.csv` (rows `vb_temporal_std`, `overlap_min`) and `calibration/thresholds.json`:

| Candidate | T | TPR | FPR | LOO TPR | LOO FPR | TPR backward / forward / sideways / sitting |
|---|---|---|---|---|---|---|
| fixed (0.7) | 0.700 | 1.000 | 0.8 | 1.000 | 0.8 | 1.0 / 1.0 / 1.0 / 1.0 |
| static_p5 | 0.089 | 0.800 | 0.1 | 0.800 | 0.2 | 0.8 / 0.9 / 0.8 / 0.7 |
| **youden (recommended)** | **0.059** | 0.800 | 0.0 | 0.800 | 0.0 | 0.8 / 0.9 / 0.8 / 0.7 |
| static_mean_k_std | −0.116 | 0.600 | 0.0 | 0.600 | 0.0 | 0.6 / 0.7 / 0.5 / 0.6 |

Result (`thresholds.json`): `recommended = {method: youden, T: 0.0588}`, `weak: false`. `static_p5` would have been preferred on a tie, but it fails the FPR limit under LOO (0.2 > 0.10). That happens because the 5th percentile of 10 values is essentially the lowest static score.

Verdict on 0.7: not supported (`thresholds.json` `supports_0_7: false`).

- Under the descriptor that separates falls (Vb `overlap_min`), the static scores are 0.085, 0.094, 0.192, 0.348, 0.366, 0.369, 0.427, 0.427, 0.781, 0.843 (`localization/localization_per_trial.csv`, `s_coarse`). 8 of 10 are below 0.7, so 0.7 marks 80% of static recordings as changed (FPR 0.8 in-sample and LOO).
- The intuition behind 0.7 does match one representation. Under Va (raw profile shape, half split), static recordings have median 0.952, p5 0.734 and min 0.687 (`coarse_similarity_by_class.csv`), so about 0.7 is the lower edge of static similarity there. But falls are just as similar under Va (median 0.938). At T = 0.7 Va flags 10% of falls and 10% of static (`threshold_candidates.csv`, `va_profile_pearson`/`half`/`fixed`: TPR 0.100, FPR 0.1), so it separates nothing.
- Conclusion: "static ≈ 0.7" is a reasonable observation for raw profiles, but 0.7 should not be used as the fall threshold. Use the calibrated T (0.059 on this dataset) and recalibrate when the data changes.
- Practical weight of this choice: on the current data, T decides the trial status and the static QC flags, not which windows are kept. 0.7 instead of 0.059 would keep one more fall trial (5 more fall windows, 969 instead of 964), see "Threshold sensitivity" in section 5. The main value of the calibration is the honest change test and the static QC (0.7 would flag 8 of 10 static recordings).

Other statistics (`threshold_candidates.csv`): with the half split, `youden` gives T 0.214, TPR 0.700, LOO FPR 0.3, and `static_p5` gives T 0.241, TPR 0.700, LOO FPR 0.2. Both fail the FPR limit under LOO. `thirds_min` `youden` (T 0.224) reaches LOO TPR 0.825 at LOO FPR 0.0, slightly above `overlap_min` (0.800). That is a difference of one fall trial, so the configured `overlap_min` was kept. Switching would change the config hash and require recalibration.

Fine-level thresholds (in-sample, from the 10 static trials, `thresholds.json`):

- `T_fine` = −0.304: the 5th percentile of each static trial's minimum s_ref.
- `static_energy_flag_dex` = 0.562: the 90th percentile of the static peak energy r_peak.

## 4. Fine localization results

From `calibration/fine_summary.csv` (row `ALL_FALL` plus subtype rows; the same values appear in `relabel/relabel_summary.json` `similarity_by_class`):

| | backward | forward | sideways | sitting | all falls | static |
|---|---|---|---|---|---|---|
| segment found (r_peak ≥ 0.3 dex) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.6 |
| sim-confirmed (s_ref_min < T_fine) | 0.1 | 0.5 | 0.5 | 0.5 | 0.4 | 0.0 |
| r_peak ≥ static_energy_flag_dex | 1.0 | 1.0 | 1.0 | 0.9 | 0.975 | 0.1 |
| median r_peak [dex] | 0.927 | 1.036 | 0.994 | 0.672 | 0.927 | 0.315 |
| median onset [s] | 0.816 | 0.891 | 1.089 | 0.746 | 0.891 | — |
| median offset [s] | 1.535 | 1.733 | 1.931 | 1.683 | 1.683 | — |
| median duration [s] | 0.693 | 0.743 | 0.743 | 0.839 | 0.693 | — |

- For all falls, onset ranges 0.600–1.683 s, offset 0.990–2.277 s and duration 0.300–1.479 s (`fine_summary.csv`). No fall segment needed the 1.5 s cap (no `OFFSET_CAPPED` flag in `localization/localization_per_trial.csv`).
- Energy and similarity onsets were compared. The similarity onset (first s_ref < T_fine after 0.6 s) exists for only 22 of 40 falls (`localization_per_trial.csv`, `onset_sim`). Where it exists, the median absolute difference from the energy onset is 0.297 s (0.249 / 0.099 / 0.495 / 0.542 s per subtype, `fine_summary.csv`). This is why energy sets the timing and similarity is only a confirmation. Similarity at 0.4 s scale is noisy, and with T_fine = −0.304 it confirms only 40% of falls (10% of fall_backward).

Plot spot-check. I looked at 21 plots in `localization/plots/`: 5 per fall subtype (backward 001, 002, 005, 009, 010; forward 001, 002, 004, 009, 010; sideways 001, 003, 006, 009, 010; sitting 002, 003, 004, 008, 010) plus static 008. These include both review/flag-status cases: sitting 003 (`REVIEW_NO_EVENT`) and static 008 (`STATIC_FLAGGED`).

- In most fall plots the energy curve has one clear burst (exceptions: the two-burst falls below), and the segment brackets it plausibly (e.g. forward 002: 0.89–1.78 s, peak 1.49 s). The windows covering 0.0–2.5 s are kept as fall. The later windows, which show only the lying phase, are postfall and are dropped. This is the intended correction.
- The first window (0.0–1.5 s) is often kept as fall because it covers ≥ 60% of the segment and contains the peak, so it still holds up to about 0.8 s of standing. Pure prefall windows are rare: 6 in total (`relabel/window_counts_before_after.csv`).
- Systematic pattern 1, two-burst falls. In sideways 003 and 010 a smaller burst at about 1.1–1.4 s precedes the main peak, and in sitting 008 a second burst at about 1.5 s follows the segment (0.60–0.99 s). Only the contiguous run around the global peak becomes the segment, so the onset is late in the first case. In the second, a window that carries real motion is marked postfall and dropped. This is a design choice (one dominant event per trial), not a bug, but it makes the segment too short for these trials.
- Systematic pattern 2, onset before 0.6 s. 7 falls carry `ONSET_AT_SEARCH_START` (e.g. sitting 010, backward 002, 005): energy already rises before 0.6 s, so the true onset may be earlier than the 0.6 s reported. This also suggests that motion sometimes starts before the 1.0 s cue.
- `BASELINE_CONTAMINATED` appears on 11 falls. In the plots (e.g. forward 001, sideways 010) it mostly fires because the post-fall lying phase is quieter than the 0.1–0.6 s baseline, not because of pre-cue motion. It is informational and does not change labels.
- fall_sitting_003 (excluded): only a weak, late energy rise at about 1.7–2.3 s, r_peak 0.516 < 0.562, and s_coarse 0.470 (unchanged). It may be a slow or gentle sitting fall rather than a bad recording. It should be checked against the video or notes before deciding to keep or re-record it.
- static_008 (flagged, kept): quiet until a short burst at about 3.1–3.5 s (r_peak 0.669). Most likely a small movement at the end of the recording. It is kept as `static` under the default `static_flag_policy: keep`.

## 5. Relabeling outcome

Status counts from `relabel/relabel_summary.json` `status_counts_total`, identical to `calibration/thresholds.json` `predicted_status_counts`:

| Status | Meaning | backward | forward | sideways | sitting | total |
|---|---|---|---|---|---|---|
| OK | coarse changed and fine sim-confirmed | 1 | 5 | 5 | 4 | 15 |
| PARTIAL_COARSE_ONLY | coarse changed, fine not sim-confirmed, segment used | 7 | 4 | 3 | 3 | 17 |
| PARTIAL_FINE_ONLY | coarse unchanged, fine event rescued by energy/similarity, segment used | 2 | 1 | 2 | 2 | 7 |
| REVIEW_NO_EVENT | excluded | 0 | 0 | 0 | 1 | 1 |

All 7 `PARTIAL_FINE_ONLY` trials are `RESCUE_ENERGY` and 1 is also `RESCUE_SIM` (`fine_summary.csv`). Static: 9 `STATIC_OK`, 1 `STATIC_FLAGGED`. ADL: 60 `ADL_REPORT_ONLY`. There are no `REVIEW_NO_FALL_WINDOW`, `REVIEW_TOO_SHORT` or `ERROR_SIMILARITY` trials.

- Excluded: `csi_fall_sitting_003_150036.csv` (trial 42, `REVIEW_NO_EVENT`, `BASELINE_CONTAMINATED`). `excluded_frac` = 0.025 (1/40), below the 0.15 warning level (`relabel_summary.json`).
- Flagged for review: `review/manual_review.csv` lists 33 trials. These are the 25 PARTIAL/REVIEW fall trials, 7 OK fall trials that carry `BASELINE_CONTAMINATED` or `ONSET_AT_SEARCH_START`, and `csi_static_008_142102.csv` (`STATIC_FLAGGED`, `ENERGY_EVENT`). Each row links its plot.

Window counts, from `relabel/window_counts_before_after.csv`. The roles are computed over all v1 windows of the class, including the excluded trial's windows. That is why fall_sitting has n_fall 45 but only 40 windows after.

| Class | Windows before | Windows after | fall | prefall | postfall | ambiguous | dropped |
|---|---|---|---|---|---|---|---|
| fall_backward | 110 | 51 | 51 | 0 | 42 | 17 | 59 |
| fall_forward | 110 | 51 | 51 | 0 | 38 | 21 | 59 |
| fall_sideways | 110 | 52 | 52 | 4 | 31 | 23 | 58 |
| fall_sitting | 110 | 40 | 45 | 2 | 41 | 22 | 70 |
| ALL_FALL | 440 | 194 | 199 | 6 | 152 | 83 | 246 |
| ALL_NONFALL (static + 6 ADL) | 770 | 770 | — | — | — | — | 0 |
| TOTAL | 1210 | 964 | | | | | 246 |

So each fall trial now contributes 3–6 fall windows instead of 11 (`localization_per_trial.csv`, `n_kept`). Most of the removed windows are post-fall lying (152). The binary balance changes from 440 fall / 770 non-fall to 194 / 770 (`relabel_summary.json` `binary_counts`).

Threshold sensitivity. Window roles depend only on the energy segment (onset, peak, offset). `T_coarse` and `T_fine` reach the output only through the trial status, and `OK`, `PARTIAL_COARSE_ONLY` and `PARTIAL_FINE_ONLY` all use the same segment labeling. Only `REVIEW_NO_EVENT` and `REVIEW_NO_FALL_WINDOW` remove a fall trial. Replaying the status rules (section 7 of the design) over `calibration/fine_per_trial.csv` (`s_coarse`, `segment_found`, `sim_confirmed`, `r_peak`, `n_fall_windows`) with `static_energy_flag_dex` = 0.562 gives:

| T_coarse | Fall trials kept | Fall windows kept |
|---|---|---|
| 0.0588 (calibrated) | 39 | 194 |
| −1 (coarse check off) | 39 | 194 |
| 0.7 (supervisor) | 40 | 199 (+ fall_sitting_003) |

Turning the fine sim confirmation off as well gives the same counts in all three rows. The only `RESCUE_SIM` trial is also `RESCUE_ENERGY` (`fine_summary.csv`, `ALL_FALL`: n_RESCUE_SIM 1, n_RESCUE_ENERGY 7). On the static side, 0.7 would flag 8 of 10 trials instead of 1, but `static_flag_policy: keep` keeps their windows either way. So the 1210 → 964 reduction comes from the energy localizer and the window geometry (coverage, peak, 0.1 s overlap rule). On this dataset the cosine analysis supplies the 0.7 verdict, the status labels, the QC flags and the review list, and decides only whether fall_sitting_003 is kept. With noisier or new data, where the energy peak is weaker, the coarse check carries more weight, because it can rescue a trial whose `r_peak` is below the flag level.

v1-equivalence check: I re-ran the pipeline with `--labeling similarity --sim-v1-equivalent`, which keeps every role with the folder label. Its X, y and trial_id are `np.array_equal` to plain v1 on all 1210 windows of all 110 trials (`compare_outputs.py` exit 0, final run). The similarity stage therefore changes only labels and window selection, never the signal or the window grid.

## 6. Quick-check proxy (v1 vs v1_sim)

`quick_check.py --n-folds 3` is a logistic-regression proxy with trial-level 3-fold CV and fall-vs-nonfall evaluation. It is not the CNN/GRU. Copies of its outputs are in `quick_check/qc_v1_sim.json` and `quick_check/qc_v1_ref.json`.

| Dataset | Windows / trials | Accuracy | Fall recall |
|---|---|---|---|
| v1 (all windows) | 1210 / 110 | 0.512 ± 0.024 | 0.372 ± 0.022 |
| v1_sim (similarity) | 964 / 109 | 0.680 ± 0.037 | 0.247 ± 0.027 |

Static windows predicted as fall drop from 51/110 (v1) to 33/110 (v1_sim), from the `predicted_fall_rate_by_subclass` field in the same files.

Caveat: these numbers are not directly comparable. v1_sim has a different class balance (194 vs 440 fall windows), different test windows (post-fall and ambiguous windows are gone from the test folds too) and one fewer trial. The accuracy gain is partly the larger non-fall share, and the lower window-level fall recall is measured on a harder, smaller set of fall windows. A fair comparison needs trial-level fall detection (any window of a fall trial predicted as fall) on both datasets with the real model. That is an ML-evaluation step and was not done here, so no improvement is claimed yet.

## 7. Limitations

- About 10 trials per class: 10 static and 40 fall trials set every threshold. With 10 static trials, FPR moves in steps of 0.1, the 5th percentile is essentially the lowest value, and the AUC CIs are wide (Vb `overlap_min` 0.830–0.983). One trial more or less can change the recommended method, as `static_p5` vs `youden` shows.
- Optimistic estimates: T_coarse is chosen on the same trials it labels, and LOO refits only the threshold. The descriptor, the split statistic and the sub-window parameters were chosen on the same data. `T_fine` and `static_energy_flag_dex` are in-sample only.
- Room- and placement-specific: the thresholds belong to this room and TX/RX placement. Recalibrate whenever data is added or the setup changes. The pipeline stops if the processing config changed (`config_hash` b87f56c3c378). It warns if the dataset changed (`data_fingerprint` c8cdcf1f587a, stored = recomputed in `relabel_summary.json`).
- One event per trial: two-burst falls get a segment that is too short (section 4).
- Cue timing unverified: the 1.0 s cue was not checked per trial, and 7 falls already show motion before 0.6 s.
- Post-fall policy: dropping post-fall windows means the model no longer learns "lying after a fall = fall". This is configurable (`postfall_policy`) and is a product decision.
- Labels only: fall windows still contain some pre-fall standing (the first window), since the 1.5 s window is longer than most falls.

## 8. How to reproduce and how to train on v1_sim

From the repo root:

```powershell
# 1. Calibrate thresholds (writes calibration/*, about 2.5 min)
python preprocessing/similarity/calibrate_threshold.py --data ./datasets --out ./preprocessing/similarity_results/calibration

# 2. Similarity-labeled dataset + localization/relabel/review reports
python preprocessing/pipeline/preprocess_pipeline_v1.py --data ./datasets --out ./preprocessing/processed/v1_sim --k 12 --labeling similarity

# Optional ablation: must equal plain v1 (check with compare_outputs.py)
python preprocessing/pipeline/preprocess_pipeline_v1.py --data ./datasets --out <tmp> --k 12 --labeling similarity --sim-v1-equivalent --sim-report-dir <tmp_reports>

# 3. Proxy check (run from preprocessing/)
python quick_check.py --data ./processed/v1_sim/shared_filtered --n-folds 3 --out <file.json>

# Unit tests
python -m unittest discover -s preprocessing/similarity/tests -t preprocessing -v
```

Always pass a separate `--sim-report-dir` with the ablation. Without it the v1-equivalent run overwrites `localization/`, `relabel/` and `review/`, which then no longer match `processed/v1_sim`.

Deviation from design section 8 item 3: the design sets the `--thresholds` default to `<sim-report-dir>/calibration/thresholds.json`. The pipeline instead always defaults to `preprocessing/similarity_results/calibration/thresholds.json` (`similarity.config.THRESHOLDS_PATH`), whatever `--sim-report-dir` is. Otherwise a run with a scratch report dir, such as the ablation above, would not find the calibrated thresholds. Pass `--thresholds <file>` to use another calibration.

To train on the new labels, set `PREPROCESSING_VERSION = "v1_sim"` in `ml_model/config.py` (default `"v1"`). `DATA_PATH` then points to `preprocessing/processed/v1_sim/shared_filtered/filtered_windows.npz`. That file has the usual `X`, `y`, `trial_id`, plus `trial_class`, `window_role`, `window_start_sec` and `source_file`. `split_v1.py` stratifies trials on `trial_class` when it is present. The labeling policies (`prefall_policy`, `postfall_policy`, `ambiguous_policy`, `fall_review_policy`, `static_flag_policy`) are in `preprocessing/similarity/config.py` and do not require recalibration.
