# Similarity-Based Preprocessing and Labeling: Design

Status: design (no pipeline code changed yet). Scope: preprocessing and labeling only. The CNN1D_GRU model, its training loop and its hyperparameters stay as they are.

## 1. Overview

Today every 4 s fall recording becomes 11 sliding 1.5 s windows, and all 11 are labeled with the fall subtype. The fall usually takes about 1 s, so several of those windows show pre-fall standing or post-fall lying that looks just like the `static` class. This design adds a similarity stage that runs before the final windows are labeled:

1. Coarse check (one value per recording): cosine similarity between parts of the recording (0–2 s vs 2–4 s, plus overlapping halves and thirds). It answers whether the recording changed at all.
2. Fine localization: a similarity curve and a motion-energy curve over 0.4 s sub-windows, compared with the recording's own pre-cue baseline. This gives an onset, peak and offset for each fall recording.
3. Relabeling: a 1.5 s window from a fall recording is labeled fall only if it covers enough of the localized fall segment and contains the impact peak. Pre-fall, post-fall and ambiguous windows are dropped by default (configurable). Fall recordings with no detectable event are excluded and listed for manual review instead of being labeled fall.

The similarity threshold is calibrated from the data (static vs fall distributions, ROC, leave-one-trial-out). It is not fixed at 0.7. The output is the same `.npz` format that `ml_model/split_v1.py` already loads, so the model retrains unchanged. The old behavior stays the default and is selected with `--labeling all_windows`.

Technology stack (locked): Python 3.13, numpy 2.1.2, scipy 1.17.1, pandas 3.0.3, scikit-learn 1.8.0, matplotlib 3.9.2 (the versions already installed; there is no requirements file in the repo). Tests use the standard-library `unittest`. pytest is not installed, and no new dependency is added.

## 2. Verified data and pipeline facts

All of these were checked against the repo and the current `datasets/` on this machine. Pilot numbers came from throwaway scripts that were deleted afterwards. `calibrate_threshold.py` (section 6) will reproduce them and is the source of truth.

Dataset
- 110 trials: 11 classes × 10 trials (`bend, fall_backward, fall_forward, fall_sideways, fall_sitting, sit_down, sit_stand, squat_down, squat_stand, static, walk`). File numbering is not always 001–010 (for example, static has 002–011). All 110 pass the v1 quality gate.
- CSV columns: `seq, timestamp_us, rssi, sc_000 … sc_055`. The `sc_*` values are already amplitudes |H| = sqrt(I²+Q²), computed in `csi_logger_headless.py::parse_line`.
- Subcarriers: the ESP32-C6 delivers 64 HT20 subcarriers. The logger drops `SKIP_IDX = {0,1,2,3, 32, 61,62,63}` (guard and DC), which leaves 56. No column in the data is null or near zero (per-subcarrier mean amplitude ranges from 16.8 to 23.7), so guard and DC removal already works. Pilot subcarriers (±7, ±21) are not removed. Their sc_* positions depend on the ESP buffer ordering, which I could not verify from the firmware. All 56 columns are kept because the model sees all 56.
- Recording duration from real timestamps: 3.97–4.09 s.
- Real packet rate: 50.6–80.8 packets/s (median about 73). Rows per trial: 201–328 (median about 300). Packets are lost unevenly: the 95th-percentile inter-packet gap is 22–55 ms and the largest is up to 144 ms.
- Uniform grid: `interpolate_trial` resamples at 1/median(dt). The median dt is 11 ms in essentially every trial, so fs = 90.9 Hz (89.4–89.7 Hz in two squat_stand trials). That gives 357–372 uniform samples per trial.
- `ml_model/config.py` says `target_fs_hz: 100`, but that is nominal. A window is `int(1.5·fs)` = 136 grid samples (1.496 s), linearly resampled to 150. The stride is `int(0.25·fs)` = 22 samples (0.242 s). Window starts fall at 0, 0.242, …, 2.42 s, which gives 11 windows per trial in every class (verified).
- Protocol (from `preprocessing/README.md`): fixed "go" cue at t = 1.00 s. Pilot energy peaks for falls are at 0.7–2.1 s (median about 1.2–1.6 s per subtype), and motion onsets are at about 0.8–1.1 s. So the fall usually sits in the first half and 2–4 s is mostly lying.

Cleaning in v1 (`preprocessing/pipeline/preprocess_pipeline_v1.py`)
- `load_trial`: numeric coercion, drop rows with NaN timestamp or subcarrier values, sort by timestamp.
- `interpolate_trial`: per-subcarrier `np.interp` onto a uniform grid using real timestamps.
- Quality gate (inline in `process_trial`): reject if duration > 6.0 s or real rate < 30 samples/s.
- `remove_dc`: causal EMA baseline subtraction, tau = 3.0 s, warm-started from the mean of the first 0.5 s. Tau is close to the trial length, so after a lasting level change (lying down) the DC-removed signal keeps a slowly decaying offset. That offset is part of what the model sees.
- `butterworth_lpf`: causal 4th-order Butterworth low-pass at 20 Hz (`sosfilt`).
- v1 has no Hampel filter (the README defers it to v1.1) and drops no subcarriers. The step brief mentions Hampel and pilot/guard removal, but those steps do not exist in v1. Adding them only for similarity would mean computing similarity on a different signal than the model sees, so they are not added.

Where windows and labels are produced today
- `make_windows(signal, fs)` returns a tuple `(windows, n_kept, 0)`, where `windows` is a list of `[150, 56]` arrays. It returns no start times. `process_trial` unpacks the tuple and returns only the list.
- `main()` labels every window with its folder name (`all_labels.extend([activity] * len(windows))`). `trial_id` comes from a counter that increments once per CSV, including rejected ones.
- It saves `shared_filtered/filtered_windows.npz` with `X` float64 `(N, 150, 56)`, `y` unicode strings such as `'fall_forward'`, and `trial_id` int64 `(N,)`. It then fits PCA (k = 12) and a scaler on everything and writes `windows.npz`, `manifest.json` and `fitted_transforms.npz`.
- The current `processed/v1/shared_filtered/filtered_windows.npz` holds 1210 windows from 110 trials, 110 windows per class.

How training consumes it
- `ml_model/config.py::DATA_PATH` points to `preprocessing/processed/v1/shared_filtered/filtered_windows.npz`.
- `ml_model/split_v1.py::load_v1_data` reads only `X`, `y` and `trial_id`. It requires `X.ndim == 3`, `X.shape[1] == 150`, `X.shape[2] == 56` and no NaN/Inf, and computes `to_binary(y)` as `str.startswith("fall_")`. Extra keys in the npz are ignored.
- `prepare_and_split_data` assigns each trial a label with `y_binary[trial_ids == t][0]`, which assumes every window in a trial has the same label. It then splits by trial, stratified on that label. The same `[0]` pattern appears in `preprocessing/quick_check.py` and `preprocessing/run_comparison.py`.
- `train_v1.py` sets `pos_weight = n_neg / n_pos` from the training split, so it adjusts automatically when there are fewer fall windows. `tune_pos_weight.py` does the same.
- `train_v1.py`, `evaluate_v1.py`, `tune_pos_weight.py` and `augment.AugmentedCSIDataset` read only the per-experiment `v1_split.npz` (`X_train`, `y_train`, ...) that `split_v1` writes. They work on single windows and never see `trial_id` or string labels, so they need no change. `evaluate_v1.py` imports `DATA_PATH` but does not use it.

Existing phase-detection code: what I could not reuse
- `phase_detection_report.py`, `inspect_trial.py` and `compare_fall_subtypes.py` import `detect_active_phase`, `CLASS_PHASE_GROUP` and `PHASE_DETECTION_PARAMS` from v1. Commit `93b4064` ("locked v1 no phase detection") removed those names, so all three scripts currently fail at import. There is nothing to reuse directly.
- The root `phase_detection_report.csv` is stale. It came from an older dataset (for example, `csi_bend_001_155335.csv` instead of the current `csi_bend_001_142608.csv`) and lists 4 trials rejected for duration that do not exist now. It is not used as data.
- What I did learn from it: the removed detector used a baseline of 0–1.0 s and `energy = Σ filtered²`, and it returned NONE_DETECTED for most fall trials. Both choices hurt falls in this protocol. The baseline overlaps fall onsets (about 0.8–1.0 s), and Σ filtered² stays high after a fall because of the EMA offset. The new localizer uses a 0.1–0.6 s baseline and variance inside each sub-window (mean removed) to avoid both problems. It keeps the old detector's structure: a threshold relative to the trial's own baseline, one dominant event per trial, and a minimum duration.

## 3. Signal representation and cosine-similarity variants

Notation: for one trial, `A ∈ R^{T×56}` is the interpolated amplitude (before DC removal) and `F ∈ R^{T×56}` is the v1 filtered signal (DC removed + LPF), which is exactly what `make_windows` slices. `cos(u,v) = u·v / (‖u‖‖v‖)` lies in [−1, 1]. `z(v) = (v − mean(v)) / std(v)` z-scores across the 56 subcarriers. For a segment `S` (a row range), `σ_k(S) = std_t F[S,k]`.

The core problem: amplitudes are all positive and are dominated by the static multipath profile, so cosine between raw vectors measures the room, not the motion. The pilot confirms this:

| Variant | Formula (segment P vs Q) | Pilot result (median per class) | Use |
|---|---|---|---|
| V0 raw profile | cos(mean_t A[P], mean_t A[Q]) | 0.998–1.000 for every class, static vs fall AUC 0.44 | Negative control only |
| V0 raw flattened | cos(vec A[P], vec A[Q]) | 0.93–0.99 for every class | Negative control only |
| V0 trial-mean centered | cos(p̄_P − μ, p̄_Q − μ), μ = trial mean | exactly −1 (see note) | Sanity check only |
| Va profile Pearson | cos(z(mean_t A[P]), z(mean_t A[Q])) | static 0.95 (p5 0.715, min 0.68), falls 0.87–0.97, AUC 0.44 | Reported, not used for decisions |
| Vb motion descriptor (chosen) | cos(z(σ(P)), z(σ(Q))) | static 0.60, falls −0.10 to 0.24, AUC 0.885 (half split), 0.92 (overlap-min) | Decision statistic |
| Vb' first-difference RMS | cos(z(rms_t ΔA[P]), z(rms_t ΔA[Q])) | static 0.67, falls 0.44–0.68 | Reported |
| Vc flattened centered matrix | cos(vec(F[P] − mean), vec(F[Q] − mean)) | about 0 for all classes | Rejected |
| Vd subcarrier-correlation matrix | cos(triu(corr A[P]), triu(corr A[Q])) | static 0.75, falls 0.76–0.91 | Reported |
| Ve PCA first component | abs(cos(pc1(A[P]), pc1(A[Q]))) | static 0.34, falls 0.44–0.96 (inverted) | Reported |

Note on V0 centered: with μ the mean of the whole trial, n_P·(p̄_P − μ) + n_Q·(p̄_Q − μ) = 0, so the two vectors always point in opposite directions and the cosine is −1 by construction. Centering only makes sense across subcarriers within each vector (Va, Vb) or against an external reference. It is kept as a unit test of the math.

Why Vb works and the others do not: σ(S) says which subcarriers fluctuate during a segment and how much. In a static recording both halves contain only receiver noise, whose per-subcarrier pattern (set by per-subcarrier SNR) stays fairly stable, so the cosine is moderately high (pilot median 0.60). When a body moves in one segment, the fluctuation pattern is set by the motion's multipath, so it decorrelates from the other segment's noise or lying pattern and the cosine drops to about 0. Vc fails because two different time intervals have no shared time alignment, so the inner product of two noise or motion series averages to about 0. Va fails because the body is a small perturbation on a dominant static or line-of-sight profile, so the 2 s mean profile shape barely changes even when the subject ends up lying down.

Cosine is scale-invariant, so Vb cannot tell weak motion from strong motion. That is why the fine level pairs the similarity curve with a variance (energy) curve, and why the coarse report also includes the log energy ratio between halves, `log10(max(e_P,e_Q)/min(e_P,e_Q))` with `e = mean F²` (pilot AUC 0.825). The energy ratio is reported but not used in the coarse decision.

Decision: Vb with the per-subcarrier temporal standard deviation of F is the only representation used for decisions (config `descriptor: "temporal_std"`). All other variants are computed and reported by the calibration script so the team can show the comparison, including why naive cosine fails.

## 4. Coarse analysis (per recording)

All statistics use Vb on F, with times converted to samples using the trial's own fs.

- `s_half`: the supervisor's split. P = [0, c), Q = [c, T), with c = T // 2 (the actual midpoint, about 2.0 s). The halves do not need equal length because σ is a per-subcarrier statistic.
- `s_overlap_min`: min over centers c ∈ {1.5, 2.0, 2.5} s of cos(z(σ[c−1.5, c)), z(σ[c, c+1.5))). This handles falls near a split boundary. Pilot falls peak at about 1.2 s, which is close to the 1.5 s center. A segment is clipped to the available samples. A center is skipped if either side is shorter than `coarse_min_segment_sec` (1.0 s).
- `s_thirds_min`: min(cos(T1,T2), cos(T2,T3)) for three equal thirds.
- The decision statistic is `s_coarse = s_overlap_min` (config `coarse_statistic`). Pilot AUC for static vs fall: 0.92 for `s_overlap_min` and 0.885 for `s_half`. All three are always written to the report. The calibration report re-ranks them with LOO. If the half split wins there, the team can switch the config key, which changes the config hash and requires recalibration.
- `coarse_changed = s_coarse < T_coarse` (strict; see the comparison convention in section 6). A NaN statistic (zero-variance descriptor) counts as not changed and gets the flag `NAN_SIM`.

What the coarse check is and is not: it detects change, not falls. ADLs also score low (pilot fall vs all non-fall AUC is 0.28–0.41 depending on the statistic, meaning ADLs are often less similar than falls). So it is only used (1) to confirm that a fall-labeled recording actually contains an event, (2) to QC static recordings, and (3) to describe ADLs.

## 5. Fine analysis (localization)

Sub-windows have length w = 0.4 s (`sub_window_sec`, n_w = round(w·fs) = 36 samples) and hop h = 0.1 s (`sub_hop_sec`, n_h = round(h·fs) = 9 samples). Sub-window i covers the half-open sample range [start_i, start_i + n_w) with start_i = i·n_h, for every i with start_i + n_w ≤ T. Its center time is t_i = (start_i + n_w/2)/fs (samples converted to seconds once). Second-valued ranges such as B are converted with `round(sec·fs)` and are half-open as well. The baseline is B = [0.1, 0.6) s (`baseline_start_sec` / `baseline_end_sec`). The first 0.1 s is skipped for filter warm-up, and the baseline ends before the earliest pilot onset (about 0.8 s) and the 1.0 s cue.

Curves per trial, all saved:
- Energy: `V(S) = mean_k var_t F[S,k]` (np.var, ddof=0). Removing the mean inside each sub-window makes it immune to the EMA step offset. `r_E(t_i) = log10(max(V(S_i), ε) / max(V(B), ε))` in dex, with ε = 1e-12.
- Similarity to baseline: `s_ref(t_i) = cos(z(σ(S_i)), z(σ(B)))`. This is the supervisor's idea at fine scale: a sharp drop marks the onset.
- Adjacent similarity: `s_adj(t_i) = cos(z(σ(S_i)), z(σ(S_i − w)))`, the previous non-overlapping sub-window. NaN for the first sub-windows. Diagnostic only.

Event localization, in order:
1. Search region: centers with t_i ≥ `baseline_end_sec` (0.6 s).
2. Peak: i* = argmax r_E over the search region, r_peak = r_E(i*), t_peak = t_{i*}. A segment is found only if r_peak ≥ `energy_floor_dex` (0.3 dex, twice the baseline variance).
3. Levels: `level_on = max(energy_floor_dex, onset_frac · r_peak)` and `level_off = max(energy_floor_dex, offset_frac · r_peak)`, with both fractions at 0.3.
4. Onset: walk backward from i* while r_E ≥ level_on. The onset is the center time of the earliest index in that run. If the run reaches the start of the search region, set onset = 0.6 s and add the flag `ONSET_AT_SEARCH_START`.
5. Offset: walk forward from i* to the first index j where r_E < level_off holds for `offset_hold_sec` (0.3 s, 3 hops) in a row. The offset is t_{j−1}, the last center above the level. If the level never stays low, the offset is the last center.
6. Duration limits (D = `max_fall_duration_sec` = 1.5 s, d = `min_fall_duration_sec` = 0.3 s): if offset − onset > D, cap the segment around the peak: onset' = max(onset, t_peak − D/2), offset' = min(offset, onset' + D), and add the flag `OFFSET_CAPPED`. This keeps t_peak ∈ [onset', offset'] (onset' ≤ t_peak because both terms are, and onset' + D ≥ t_peak + D/2) and the duration ≤ D. If offset − onset < d, expand symmetrically around t_peak to d, clipped to [0, T/fs]. The fall segment is F_seg = [onset, offset] (closed; it is a set of center times, not samples).
7. Similarity confirmation: `s_ref_min` = nanmin s_ref over centers in F_seg. `sim_confirmed = s_ref_min < T_fine` (strict). `onset_sim`, the first center ≥ 0.6 s with s_ref < T_fine, is reported next to the energy onset for comparison but does not drive labeling.
8. Baseline check: `log10(V(B)/V(last 0.5 s)) > energy_floor_dex` adds the flag `BASELINE_CONTAMINATED`, meaning there was more motion before the cue than at the end.

Why energy sets the timing and similarity confirms: in a 0.4 s sub-window the scale-invariant descriptor is noise-dominated until the motion dominates, so s_ref is a noisier timing signal. r_E is monotonic in motion strength and can be thresholded relative to the trial's own peak. In the pilot, a simple energy version found segments in 39 of 40 fall trials, with onsets of 0.79–1.09 s. Both onset estimates are saved, so the report can show how well they agree.

Pilot hints for the thresholds: the per-trial minimum of s_ref is −0.27 to 0.13 for static and has a median of −0.37 for falls. The per-trial maximum of r_E is 0.15–1.12 for static and has a 10th percentile of 0.77 for falls.

## 6. Threshold calibration (`calibrate_threshold.py`)

Inputs: every trial that passes the v1 quality gate, loaded through `process_trial(..., return_meta=True)`. That is the same code path as the pipeline, with no second copy of the cleaning.

Steps:
1. Compute every variant (V0–Ve) × {half, overlap_min, thirds_min} for every trial, giving `coarse_similarity_per_trial.csv`. Per-class summaries go to `coarse_similarity_by_class.csv` (n, mean, std, min, p5, p25, median, p75, max).
2. ROC per variant and statistic. Positives are the 4 fall subtypes pooled and negatives are static. The score is −s, so lower similarity means more fall-like. Report the AUC with a 95% CI from a stratified bootstrap (`bootstrap_n` = 2000, `random_seed` = 42). A secondary ROC of fall vs all non-fall is report-only and is expected to be weak. Results go to `roc_auc.csv` and `plots/roc_<variant>.png`.
3. Candidate thresholds for the decision statistic (Vb + `coarse_statistic`):
   - (i) `fixed`: 0.7, the supervisor's value (`fixed_threshold`).
   - (ii) `static_p5`: np.percentile(static, 5), linear interpolation (`static_percentile`).
   - (iii) `youden`: the cut between two observed scores that maximizes TPR − FPR on static vs fall. It is computed directly on s, not taken from `sklearn.roc_curve` (whose thresholds are observed values with a `score ≥ thr` convention, which would flip the trial at the cut relative to `s < T`):
     ```python
     s_all = np.unique(np.r_[s_static, s_fall])          # sorted, NaN removed beforehand
     cuts = (s_all[:-1] + s_all[1:]) / 2                  # never equal to an observed score
     J = np.array([(s_fall < T).mean() - (s_static < T).mean() for T in cuts])
     T_youden = float(cuts[int(np.argmax(J))])            # ties: first, i.e. lowest T
     ```
     If `s_all` has fewer than 2 distinct values, `youden` is NaN and is never recommended.
   - (iv) `static_mean_k_std`: mean − k·std (ddof=1) of static, with k = 2.0 (`static_k_std`).

   Comparison convention (used everywhere): "changed / below threshold" is always the strict `s < T`, for `coarse_changed`, in-sample and LOO TPR/FPR, `STATIC_FLAGGED`, `LOW_COARSE_SIM`, `sim_confirmed` and the ADL "share below T". Energy comparisons stay non-strict: `r_peak ≥ energy_floor_dex`, `r_peak ≥ static_energy_flag_dex`, `r_E ≥ level_on`. NaN scores are dropped from calibration (counted in `counts.nan`) and count as "not changed" in the pipeline. ROC AUC uses `sklearn.metrics.roc_auc_score` on score = −s, where ties count 0.5; it is a separability summary only and is not used to pick T.
4. For each candidate, compute in-sample TPR (falls with s < T) and FPR (static with s < T), TPR per fall subtype, and the share of each ADL class below T (descriptive). Then run leave-one-trial-out over the static and fall trials: for each held-out trial, recompute the data-driven candidates without it and classify it. (i) does not change. (ii) and (iv) change only when a static trial is held out. (iii) changes for any held-out trial. Report LOO TPR and FPR. Results go to `threshold_candidates.csv`.
5. Recommendation rule (deterministic, `threshold_method: "auto"`): among the candidates whose LOO FPR ≤ `max_static_fpr` (0.10), choose the one with the highest LOO TPR. Ties go to (ii) > (iv) > (iii) > (i), because static-anchored thresholds do not reuse the fall labels being cleaned. If no candidate meets the FPR limit, choose the one with the lowest LOO FPR and set `"weak": true`.
6. Verdict on 0.7: `supports_0_7 = true` only if 0.7 meets the FPR limit and its LOO TPR is within 0.05 of the recommended candidate.
7. Fine thresholds. Both use per-trial statistics, so they match the per-trial values they are compared against in section 5:
   - `T_fine` is the `fine_sim_percentile` (5th) percentile, by linear interpolation, of the per-static-trial `s_ref_min`, taken as the minimum of s_ref over the whole search region (centers ≥ `baseline_end_sec`). A fall's `s_ref_min` is taken over its segment, which is a subset of the search region. A static trial's minimum over the full region is therefore always ≤ its minimum over any segment, which makes this reference conservative. A percentile over pooled static sub-windows is not used: comparing a per-trial minimum against it would confirm most static trials too. Pilot hint: T_fine is about −0.25 (static per-trial minima −0.27 to 0.13, fall median −0.37). So sim confirmation is strict: roughly a third to a half of falls are expected not to be sim-confirmed. That is why it is not the only rescue path for coarse misses (section 7, `PARTIAL_FINE_ONLY`).
   - `static_energy_flag_dex` is the `static_energy_flag_percentile` (90th) percentile of the per-static-trial r_peak. It has two uses: static QC (`ENERGY_EVENT`), and the energy rescue of fall trials that miss the coarse check (`RESCUE_ENERGY`, section 7). A fall whose motion energy exceeds what 90% of static trials ever reach is treated as having a real event even if its descriptor shape did not change much. Pilot hint: this value is about 0.9 dex, and the fall r_peak 10th percentile is 0.77 dex, so most falls clear it.
   - Order inside the script: compute curves for all trials, derive `T_fine` and `static_energy_flag_dex` from static, then run `localize_event` on every trial with those values. Then run the pipeline's own `relabel.trial_status` and `relabel.window_roles` on every trial (with the recommended `T_coarse`, the default policies and the `window_starts` from `process_trial` meta) to get the status each trial would receive. This fills `fine_summary.csv` and `predicted_status_counts`. `T_fine` and `static_energy_flag_dex` are in-sample only. With 10 static trials, a LOO estimate would just repeat the coarse caveat.
   - Predicted fall loss: `predicted_status_counts` holds, per fall subtype, the count of each status (OK, PARTIAL_COARSE_ONLY, PARTIAL_FINE_ONLY, REVIEW_NO_EVENT, REVIEW_NO_FALL_WINDOW, REVIEW_TOO_SHORT, ERROR_SIMILARITY) plus `excluded_frac` = excluded fall trials / gated fall trials under the default policies. If `excluded_frac` > `max_fall_exclusion_frac` (0.15, about 6 of 40 trials), calibrate prints `[WARN] <n>/<N> fall trials would be excluded (> max_fall_exclusion_frac) -- inspect fine_summary.csv / localization plots before training`. It is a warning, not an error, because exclusion is the configured behavior. The pilot did not quantify the post-rescue loss, so this number is first known when calibrate runs.
   - By construction, about 1 in 10 static trials will exceed the p90 energy value and about 1 in 20 will fall below the p5 values. So 1–2 `STATIC_FLAGGED` trials are expected and do not mean the data is bad. They are kept by default (`static_flag_policy: "keep"`) and listed for review.
8. Write `thresholds.json` with this exact schema:

```json
{
  "version": "sim_v1",
  "config_hash": "<12 hex>",
  "descriptor": "temporal_std",
  "coarse_statistic": "overlap_min",
  "candidates": {"fixed": 0.7, "static_p5": 0.089, "youden": 0.032, "static_mean_k_std": -0.116},
  "loo": {"<candidate>": {"tpr": 0.0, "fpr": 0.0}},
  "recommended": {"method": "static_p5", "T": 0.089},
  "weak": false,
  "supports_0_7": false,
  "T_fine": -0.25,
  "static_energy_flag_dex": 0.9,
  "counts": {"static": 10, "fall": 40, "adl": 60, "nan": 0},
  "predicted_status_counts": {
    "fall_forward": {"OK": 0, "PARTIAL_COARSE_ONLY": 0, "PARTIAL_FINE_ONLY": 0, "REVIEW_NO_EVENT": 0,
                     "REVIEW_NO_FALL_WINDOW": 0, "REVIEW_TOO_SHORT": 0, "ERROR_SIMILARITY": 0},
    "...": {},
    "excluded_frac": 0.0
  },
  "data_fingerprint": "<12 hex>",
  "exclude_classes": [],
  "caveats": ["..."]
}
```

   `data_fingerprint` is the first 12 hex characters of sha256 over `json.dumps({"trials": sorted("<activity>/<file name>" for every trial that passed the v1 gate and is not in an excluded class), "exclude_classes": sorted(exclude_classes)})`. It is computed by `config.data_fingerprint(trial_keys, exclude_classes)`. The pipeline recomputes it after its trial loop, over its own gated trials minus the stored `exclude_classes`, and prints `[WARN] calibration data differs from current dataset (fingerprint a≠b) -- consider re-running calibrate_threshold.py` on mismatch. This is not fatal: adding a few recordings does not invalidate a threshold, but the user should know the calibration is out of date. The fingerprint and match result are written to `relabel_summary.json`.

   The `candidates` are computed for the configured `coarse_statistic` only. The other statistics are in `threshold_candidates.csv`. The `config_hash` is the first 12 hex characters of sha256 over `json.dumps(sub, sort_keys=True)`, where `sub` holds exactly these keys (`HASH_KEYS` in `config.py`): SIMILARITY_CONFIG `descriptor, coarse_statistic, coarse_overlap_centers_sec, coarse_overlap_half_sec, coarse_min_segment_sec, fixed_threshold, static_percentile, static_k_std, max_static_fpr, sub_window_sec, sub_hop_sec, baseline_start_sec, baseline_end_sec, fine_sim_percentile, static_energy_flag_percentile`, plus the v1 constants `DC_EMA_TAU_SEC, BUTTER_ORDER, BUTTER_CUTOFF, WINDOW_SEC, STRIDE_SEC`. The hash is always computed as `config_hash(cfg, v1_constants)`, where the caller builds `v1_constants = {"DC_EMA_TAU_SEC": v1.DC_EMA_TAU_SEC, "BUTTER_ORDER": v1.BUTTER_ORDER, "BUTTER_CUTOFF": v1.BUTTER_CUTOFF, "WINDOW_SEC": v1.WINDOW_SEC, "STRIDE_SEC": v1.STRIDE_SEC}` from the v1 module (calibrate and the v1 pipeline both import it), so `similarity/config.py` never imports v1. Keys that only affect labeling (`energy_floor_dex`, the `*_frac` keys, durations, policies), reporting (`bootstrap_n`, `random_seed`, `plot_localization`, `max_fall_exclusion_frac`) or the choice among already-computed candidates (`threshold_method`) are deliberately left out. Changing them takes effect without recalibration.
9. Resolving `T_coarse` at pipeline time (`relabel.load_thresholds`): if `threshold_method == "auto"`, use `recommended.T`. If it is `"fixed"`, use `SIMILARITY_CONFIG["fixed_threshold"]`. Otherwise use `candidates[threshold_method]`. The method used and the resolved value are written to `relabel_summary.json` and the manifest.

Expected outcome (pilot, in-sample, n = 10 static and 40 fall; the pilot Youden value predates the midpoint rule in step 3 and may shift slightly, its TPR/FPR do not):

| Statistic | Candidate | T | Fall TPR | Static FPR |
|---|---|---|---|---|
| Vb overlap_min | 0.7 | 0.700 | 1.00 | 0.80 |
| Vb overlap_min | static_p5 | 0.089 | 0.80 | 0.10 |
| Vb overlap_min | youden | 0.032 | 0.78 | 0.00 |
| Vb overlap_min | mean−2sd | −0.116 | 0.60 | 0.00 |
| Vb half | static_p5 | 0.241 | 0.70 | 0.10 |
| Va profile Pearson | 0.7 | 0.700 | 0.10 | 0.10 |

What this means for the supervisor's 0.7: 0.7 is roughly the lower tail of static similarity for raw profile shape (Va: static p5 = 0.715, mean − 2sd = 0.689), so the observation itself is plausible. But under Va, falls are just as similar as static, so 0.7 separates nothing. Under the representation that does separate falls (Vb), static recordings center at about 0.4–0.6, and 0.7 would mark 80% of static recordings as changed. The pilot therefore does not support 0.7 as a fall threshold. The expected recommendation is a static-anchored value around 0.05–0.25, depending on the statistic. The calibration script makes the final call.

Honest limits: 10 static trials make the 5th percentile essentially the smallest one or two values, FPR moves in steps of 0.1, and the bootstrap CI will be wide. The thresholds are specific to this room and TX/RX placement and must be recalibrated whenever data is added or the setup changes. The config hash enforces recalibration when processing parameters change, and the data fingerprint warns when the dataset changed. Coarse TPR of about 0.8 means about 1 in 5 falls (about 8 of 40) show no clear half-vs-half change. Those trials are kept only if the fine level finds an event that is either sim-confirmed or stronger in energy than 90% of static trials (`PARTIAL_FINE_ONLY` with `RESCUE_SIM` / `RESCUE_ENERGY`, section 7). The rest are excluded and listed for review. How many falls end up excluded is not known from the pilot; calibrate reports it per subtype (`predicted_status_counts`, `fine_summary.csv`) and warns above `max_fall_exclusion_frac`.

## 7. Trial status and labeling/slicing rules

Per-trial status comes from a closed set and is computed by one pure function, `relabel.trial_status(activity, meta, coarse, loc, thr, cfg)`, which calibrate also uses. "fall" below means the folder name starts with `fall_`; "ADL" means any class that is neither fall nor `static`.

| # | Trial class | Condition | Status | Windows (default policy) |
|---|---|---|---|---|
| 1 | any | v1 load, interpolation, gate or windowing failure (`meta["status"]` ≠ `"OK"`) | `TOO_FEW_ROWS` / `INTERP_FAILED` / `REJECTED_DURATION` / `REJECTED_SAMPLE_RATE` / `NO_WINDOWS` / `ERROR` | none (same as v1); no policy applies |
| 2 | any | duration T/fs < `min_trial_sec` (3.0 s); similarity is not computed | `REVIEW_TOO_SHORT` | fall: review path. static/ADL: all v1 windows, `[WARN]` |
| 3 | any | exception inside the similarity stage | `ERROR_SIMILARITY` | fall: review path. static/ADL: all v1 windows |
| 4 | fall | ¬segment_found (r_peak < `energy_floor_dex`) | `REVIEW_NO_EVENT` | review path |
| 5 | fall | coarse_changed ∧ sim_confirmed | `OK` | segment labeling |
| 6 | fall | coarse_changed ∧ ¬sim_confirmed | `PARTIAL_COARSE_ONLY` | `partial_policy` (`"use_segment"`) |
| 7 | fall | ¬coarse_changed ∧ (sim_confirmed ∨ r_peak ≥ `static_energy_flag_dex`) | `PARTIAL_FINE_ONLY`, flags `RESCUE_SIM` and/or `RESCUE_ENERGY` | `partial_policy` (`"use_segment"`) |
| 8 | fall | otherwise (¬coarse_changed, weak event, not sim-confirmed) | `REVIEW_NO_EVENT` | review path |
| 9 | static | coarse_changed ∨ r_peak ≥ `static_energy_flag_dex` | `STATIC_FLAGGED` | `static_flag_policy` (`"keep"`: all windows as `static`; `"exclude"`: none) |
| 10 | static | otherwise | `STATIC_OK` | all windows as `static` |
| 11 | ADL | always | `ADL_REPORT_ONLY` | all windows with the folder label (v1 behavior) |
| 12 | fall | evaluated after window roles, for trials on segment labeling: no window has role `fall` | `REVIEW_NO_FALL_WINDOW` (replaces the status from rows 5–7) | review path |

Precedence: rows 1 → 12 in order, the first match wins, except row 12, which is evaluated last and overrides rows 5–7. Rows 4–8 are only reached for fall, 9–10 for static, 11 for ADL. Rows 1–11 are a function of the trial alone, so `trial_status` is unit-testable without windows. Row 12 needs `window_roles`.

Paths for fall trials:
- Segment labeling: compute `window_roles`, then map each role through its policy (below).
- `partial_policy`: `"use_segment"` (default) sends PARTIAL trials to segment labeling. `"review"` sends them to the review path.
- Review path, controlled by `fall_review_policy`: `"exclude"` (default) produces no windows. `"keep_all_as_fall"` keeps every v1 window with the folder label and `window_role = "full"`, exactly as v1. All four review statuses (`REVIEW_NO_EVENT`, `REVIEW_NO_FALL_WINDOW`, `REVIEW_TOO_SHORT`, `ERROR_SIMILARITY`) and `partial_policy: "review"` use this one policy. Nothing is hard-coded as excluded.

Flags form a closed set. Each one is set only by the condition below and is written as a `;`-joined list column.

| Flag | Set when | Set for |
|---|---|---|
| `NAN_SIM` | s_coarse is NaN, or every s_ref in the search region is NaN | any trial with similarity computed |
| `BASELINE_ZERO` | V(B) < ε (1e-12), so ε clamping was applied | same |
| `BASELINE_CONTAMINATED` | section 5 step 8 | same |
| `ONSET_AT_SEARCH_START` | section 5 step 4 | same, only when segment_found |
| `OFFSET_CAPPED` | section 5 step 6 | same, only when segment_found |
| `RESCUE_SIM` | status `PARTIAL_FINE_ONLY` and sim_confirmed | fall |
| `RESCUE_ENERGY` | status `PARTIAL_FINE_ONLY` and r_peak ≥ `static_energy_flag_dex` | fall |
| `LOW_COARSE_SIM` | coarse_changed (s_coarse < T_coarse) | static only (a reason for `STATIC_FLAGGED`) |
| `ENERGY_EVENT` | r_peak ≥ `static_energy_flag_dex` | static only (a reason for `STATIC_FLAGGED`) |

ADL trials get the localization flags in `localization_per_trial.csv` for description, but no ADL-specific flags, because ADLs are expected to change. `review/manual_review.csv` gets one row per trial whose status is not in {`OK`, `STATIC_OK`, `ADL_REPORT_ONLY`}, or that is a fall or static trial with a non-empty flag list. ADL trials appear there only for statuses from rows 1–3. The `reason` column is a fixed text per status (for example `REVIEW_NO_EVENT` gives "no localized event: coarse unchanged and fine event weak/unconfirmed").

Window roles for fall trials on segment labeling. The windows are exactly the v1 grid: start index s_k = k·int(0.25·fs), length L = int(1.5·fs). Each window covers the half-open interval [ws, we) = [s_k/fs, (s_k+L)/fs). Using `(s_k+L)/fs` rather than the last sample's time `(s_k+L−1)/fs` is intentional: consecutive samples tile time without gaps, and interval lengths are exactly L/fs. With F_seg = [onset, offset] and coverage `cov = len([ws,we) ∩ F_seg) / (offset − onset)` (interval lengths in seconds; offset − onset ≥ `min_fall_duration_sec` > 0, so this is always defined), roles are assigned in the order below and the first match wins:
1. `fall`: cov ≥ `fall_min_coverage` (0.6) and, if `fall_require_peak` (True), ws ≤ t_peak < we. The label stays the subtype (for example `fall_forward`), so the binary label is 1.
2. `prefall`: we ≤ onset + `nonfall_max_overlap_sec` (0.1).
3. `postfall`: ws ≥ offset − `nonfall_max_overlap_sec`.
4. `ambiguous`: anything else.

The order matters only for non-default values (for example, `fall_min_coverage` = 0.2 lets a short window overlap both the fall rule and the prefall rule); with the defaults the four sets are disjoint.

Roles map to outputs as follows:
- `prefall_policy`: `"drop"` (default), `"relabel"` (label `prefall_label` = `"prefall_static"`), or `"keep_fall"` (folder label).
- `postfall_policy`: `"drop"` (default), `"relabel"` (label `postfall_label` = `"postfall_lying"`), or `"keep_fall"`.
- `ambiguous_policy`: `"drop"` (default) or `"keep_fall"`.
- Kept windows keep their v1 order within the trial. Dropping removes windows and never reorders them.

v1-equivalent ablation. `similarity/config.py` defines:
```python
V1_EQUIVALENT = dict(prefall_policy="keep_fall", postfall_policy="keep_fall",
                     ambiguous_policy="keep_fall", fall_review_policy="keep_all_as_fall",
                     partial_policy="use_segment", static_flag_policy="keep")
```
Guarantee: running `--labeling similarity` with `{**SIMILARITY_CONFIG, **V1_EQUIVALENT}` gives `X`, `y` and `trial_id` that are `np.array_equal` to `--labeling all_windows`. Every gated trial then yields all its v1 windows, in v1 order, with the folder label: fall trials on segment labeling keep every role as fall, every fall review path keeps all windows, static and ADL always keep all windows, and gate failures produce none in both modes. The ablation is exposed as the CLI flag `--sim-v1-equivalent` (applies the overrides; recorded in the manifest), so it can be run on real data and not only in tests. `--labeling all_windows` remains the plain v1 path and needs no thresholds file.

Worked example with typical pilot values (F_seg = [0.9, 2.0], t_peak = 1.3). Window starts 0.24–1.21 s give cov 0.76–1.0 and contain the peak, so they are fall (5 windows). The window at 0.0 (cov 0.55) and the windows at 1.45 and 1.69 are ambiguous. Starts 1.94, 2.18 and 2.42 are postfall. About 5 of 11 windows stay fall, so roughly 200 fall windows instead of 440. Since the onset is usually before 1.5 s, a pure prefall window rarely exists in this protocol, so the main correction is removing the post-fall lying windows, which look like `static`. The real counts are written to `relabel_summary.json`.

Why drop by default: dropped windows cannot inject wrong labels, and dropping keeps every fall trial homogeneous (all remaining windows have label 1). The unchanged trial-level stratification `y[trial_ids == t][0]` in `split_v1.py`, `quick_check.py` and `run_comparison.py` therefore stays correct with no consumer change. The relabel policies make trials mixed, so section 8 adds a `trial_class` key and a guarded stratification fix. Whether post-fall lying should count as "fall" for an alarm is a product decision. It is configurable and not decided here.

Invariant: relabel names must not start with `"fall"`. `to_binary` checks the prefix `"fall_"` and `quick_check.merge_fall_subtypes` checks `"fall"`. `validate_config()` enforces this at startup.

## 8. Config, code placement and integration

New package `preprocessing/similarity/`. Its core modules are pure numpy functions on arrays and do not import v1. Only the CLI entry point imports the v1 loader.

| File | Contents |
|---|---|
| `__init__.py` | empty (repo convention) |
| `config.py` | `SIMILARITY_CONFIG` dict, `HASH_KEYS` tuple (section 6 step 8), `V1_EQUIVALENT` dict (section 7), `validate_config(cfg)`, `config_hash(cfg, v1_constants)` (the caller passes the v1 constants so this module does not import v1), `data_fingerprint(trial_keys, exclude_classes)`, `THRESHOLDS_PATH` default |
| `descriptors.py` | `cosine(u, v)` (NaN on a zero norm), `zscore(v)`, `temporal_std(F_seg)`, `profile(A_seg)`, `diff_rms(A_seg)`, plus one function per variant V0–Ve: `variant_<name>(A, F, P, Q) -> float` |
| `coarse.py` | `coarse_stats(A, F, fs, cfg) -> dict` (s_half, s_overlap_min, s_thirds_min, energy_log_ratio, plus every variant for calibration) |
| `localize.py` | `fine_curves(F, fs, cfg) -> dict(t, r_E, s_ref, s_adj, V_base)` and `localize_event(curves, cfg, T_fine) -> dict(onset, peak, offset, r_peak, s_ref_min, onset_sim, segment_found, sim_confirmed, flags)` |
| `relabel.py` | `load_thresholds(path, cfg, v1_constants) -> dict` (validates, checks the hash, resolves `T_coarse`), `trial_status(activity, meta, coarse, loc, thr, cfg) -> (status, flags)` (rows 1–11 of the section 7 table), `window_roles(starts, win_len, fs, seg, t_peak, cfg) -> list[str]`, `relabel_trial(activity, meta, windows, cfg, thr) -> TrialResult(windows, labels, roles, start_sec, report_row, window_rows, curve_rows)` (calls the three above, applies row 12 and the policies) |
| `reporting.py` | CSV/JSON writers and matplotlib plots (Agg backend, as in `evaluate_v1.py`) |
| `calibrate_threshold.py` | CLI: `python preprocessing/similarity/calibrate_threshold.py --data ./datasets --out ./preprocessing/similarity_results/calibration [--exclude-classes ...]` |
| `tests/test_*.py` | unittest (section 11) |

Import mechanics: run as a script, `calibrate_threshold.py` inserts `preprocessing/` and `preprocessing/pipeline/` into `sys.path` and then uses package-qualified imports (`from similarity.config import ...`), so it never resolves the wrong `config.py`. v1 imports `similarity.*` lazily inside the `--labeling similarity` branch, after inserting `Path(__file__).resolve().parents[1]` into `sys.path`.

`SIMILARITY_CONFIG` (in `preprocessing/similarity/config.py`, same style as `feature_selection/config.py` and `PREPROCESSING_CONFIG`):

```python
SIMILARITY_CONFIG = {
    "version": "sim_v1",
    # representation
    "descriptor": "temporal_std",
    # coarse
    "coarse_statistic": "overlap_min",          # "half" | "overlap_min" | "thirds_min"
    "coarse_overlap_centers_sec": [1.5, 2.0, 2.5],
    "coarse_overlap_half_sec": 1.5,
    "coarse_min_segment_sec": 1.0,
    # threshold selection
    "threshold_method": "auto",                 # "auto" | "fixed" | "static_p5" | "youden" | "static_mean_k_std"
    "fixed_threshold": 0.7,
    "static_percentile": 5.0,
    "static_k_std": 2.0,
    "max_static_fpr": 0.10,
    "bootstrap_n": 2000,
    "random_seed": 42,
    # fine localization
    "sub_window_sec": 0.4,
    "sub_hop_sec": 0.1,
    "baseline_start_sec": 0.1,
    "baseline_end_sec": 0.6,
    "energy_floor_dex": 0.3,
    "onset_frac": 0.3,
    "offset_frac": 0.3,
    "offset_hold_sec": 0.3,
    "min_fall_duration_sec": 0.3,
    "max_fall_duration_sec": 1.5,
    "fine_sim_percentile": 5.0,
    "static_energy_flag_percentile": 90.0,
    "min_trial_sec": 3.0,
    # labeling / slicing
    "fall_min_coverage": 0.6,
    "fall_require_peak": True,
    "nonfall_max_overlap_sec": 0.1,
    "prefall_policy": "drop",                   # "drop" | "relabel" | "keep_fall"
    "prefall_label": "prefall_static",
    "postfall_policy": "drop",                  # "drop" | "relabel" | "keep_fall"
    "postfall_label": "postfall_lying",
    "ambiguous_policy": "drop",                 # "drop" | "keep_fall"
    "fall_review_policy": "exclude",            # "exclude" | "keep_all_as_fall"
    "partial_policy": "use_segment",            # "use_segment" | "review" (-> fall_review_policy)
    "static_flag_policy": "keep",               # "keep" | "exclude"
    # reporting
    "plot_localization": "falls_and_flagged",   # "falls_and_flagged" | "all" | "none"
    "max_fall_exclusion_frac": 0.15,            # WARN threshold only, not hashed
}
```

Changes to `preprocess_pipeline_v1.py` (default behavior unchanged):
1. New helper `window_start_indices(n_samples, fs, window_sec=WINDOW_SEC, stride_sec=STRIDE_SEC) -> (starts, win_len)`. `make_windows` calls it, so the relabeler and v1 share one window grid.
2. `process_trial(path, activity, verbose=False, return_meta=False)`. With `return_meta=True` it returns `(windows, meta)`, where meta = `{status, fs, interp, filtered, window_starts, win_len, diag}`, and every early return sets `status`: `TOO_FEW_ROWS` (< 10 rows), `INTERP_FAILED`, `REJECTED_DURATION`, `REJECTED_SAMPLE_RATE`, `NO_WINDOWS` (make_windows returned none), `ERROR` (the existing `except` branch, with `meta["error_stage"] = stage`), otherwise `OK`. `meta["interp"] = signal.copy()` is taken immediately after `interpolate_trial` and before `signal = remove_dc(...)` reassigns the name, so it is the amplitude A of section 3. `meta["filtered"]` is the array passed to `make_windows`. With the default it returns a plain list as today, and the printed messages are unchanged.
3. New CLI flags: `--labeling {all_windows,similarity}` (default `all_windows`), `--sim-report-dir` (default `preprocessing/similarity_results`), `--thresholds` (default `<sim-report-dir>/calibration/thresholds.json`), and `--sim-v1-equivalent` (store_true; applies `V1_EQUIVALENT` on top of `SIMILARITY_CONFIG`; ignored with a `[WARN]` in `all_windows` mode).
4. In `main()` with `--labeling similarity`: validate the config and load the thresholds before the loop (fatal on error). For each trial, call `relabel_trial` and extend X/y/trial_id from its result. `trial_id` keeps the v1 counter semantics, so the same file gets the same id. `shared_filtered/filtered_windows.npz` keeps `X` float64 `(N,150,56)`, `y` unicode and `trial_id` int64 exactly as in v1 and gains four aligned `(N,)` arrays: `trial_class` (unicode folder name), `window_role` (unicode: `fall`/`prefall`/`postfall`/`ambiguous`/`full` for non-fall trials and for kept REVIEW trials), `window_start_sec` (float64) and `source_file` (unicode CSV name). All are plain unicode/float arrays, so they load without pickling. `windows.npz` (the PCA output) keeps only `X, y, trial_id` as in v1. Reports are written before the npz. The manifest records `pipeline_version: "v1_sim"`, `active_phase_selection: true`, `window_selection: "similarity_localized"`, the effective `SIMILARITY_CONFIG` (after any `V1_EQUIVALENT` overrides, plus `"v1_equivalent": true|false`), the thresholds used, `config_hash`, `data_fingerprint` with its match result, and the counts. In similarity mode `class_counts` is recomputed from the final saved labels, `dict(zip(*np.unique(y, return_counts=True)))` with int values, so it includes relabel names such as `prefall_static` if they are used. The v1 per-folder `per_class_counts` (windows produced per folder before relabeling) is stored next to it as `class_counts_by_folder`. The printed "Class balance:" line shows the final counts. After the trial loop and before the reports, `main()` computes `excluded_frac` over gated fall trials and prints the same `[WARN]` as calibrate when it exceeds `max_fall_exclusion_frac`. In `all_windows` mode the npz and manifest are exactly as today, with no extra keys.

Run:
```bash
python preprocessing/similarity/calibrate_threshold.py --data ./datasets --out ./preprocessing/similarity_results/calibration
python preprocessing/pipeline/preprocess_pipeline_v1.py --data ./datasets --out ./preprocessing/processed/v1_sim --k 12 --labeling similarity
```

Training side (data selection and splitting only; model files untouched):
- `ml_model/config.py`: add `PREPROCESSING_VERSION = "v1"` (set it to `"v1_sim"` to train on the relabeled data). `DATA_PATH` is built from it. `DATA_PATH = BASE_DIR / ".." / "preprocessing" / "processed" / PREPROCESSING_VERSION / "shared_filtered" / "filtered_windows.npz"`, `PREPROCESSING_CONFIG["version"] = PREPROCESSING_VERSION` and `PREPROCESSING_CONFIG["labeling"] = "similarity" if PREPROCESSING_VERSION == "v1_sim" else "all_windows"`. Any other value of `PREPROCESSING_VERSION` keeps meaning "a v1-format folder under processed/" and maps to `"all_windows"`. This file has uncommitted local edits right now, so the implementer must edit only these lines and keep the rest.
- `ml_model/split_v1.py`: `load_v1_data` keeps its 3-tuple return, so other callers are unaffected. In `prepare_and_split_data`, after loading, open the npz again (`np.load(data_path)`). If `"trial_class"` is in `.files`, set `strat = to_binary(trial_class)`, otherwise `strat = y_binary`. Then `trial_labels = [strat[trial_ids == t][0] ...]`. For v1 data this is identical, and it is correct for mixed-label trials. Also check that `len(trial_class) == len(X)` and raise `ValueError` otherwise.
- `preprocessing/quick_check.py` and `preprocessing/run_comparison.py`: both currently stratify folds on the window array they train on (`y_merged = to_binary(y)` with values `"fall"`/`"nonfall"`). Add an optional `strat=None` argument to `trial_level_kfold` / `trial_level_split`. When it is given, trial labels come from `strat[trial_ids == tid][0]`. When `"trial_class"` is in the npz, `main()` passes `strat = to_binary(npz["trial_class"])` (each script's own `to_binary`). Without it, behavior is unchanged. Training and test labels stay the window labels.
- `preprocessing/README.md`: a short "Part 6 — Similarity-based labeling" section with the two commands above.

Invariant ownership:
- A window can have binary label 1 only if it comes from a fall_* trial and either has role `fall` (localized segment, cov ≥ `fall_min_coverage`, peak inside) or was kept by an explicit `keep_fall` / `keep_all_as_fall` policy (none are active by default): owned by `relabel.window_roles`/`relabel_trial`, the only place labels are created in similarity mode. v1 `main()` just consumes them.
- Relabel names never start with "fall": owned by `validate_config`, because three consumers depend on the prefix.
- The window grid is identical to the model windows: owned by v1 `window_start_indices`, the single implementation.
- Similarity uses the model's signal: in the pipeline, `relabel_trial` receives the exact `filtered` array that `make_windows` sliced. The calibration script uses the same `process_trial`.
- Thresholds match the processing parameters: owned by the `relabel.load_thresholds` hash check.
- No trial leakage: v1 `trial_id` counter and `split_v1` trial-level split, unchanged.

## 9. Input validation and error handling

Validation:

| Input | Rule | On failure |
|---|---|---|
| `--labeling` | required choice, default `all_windows` | argparse error, exit 2 |
| `--sim-report-dir` | optional path, created with `mkdir(parents=True, exist_ok=True)` | OSError propagates: fatal before any processing |
| `--thresholds` | file must exist when `--labeling similarity` | fatal: `[ERROR] thresholds file not found: <path> -- run calibrate_threshold.py first` |
| thresholds.json | valid JSON with the section 6 schema. Required keys: `config_hash, coarse_statistic, candidates, recommended.method, recommended.T, T_fine, static_energy_flag_dex`. `coarse_statistic` must equal the config value. Cosine values (`candidates.*`, `recommended.T`, `T_fine`) finite and in [−1, 1]. Energy value finite | fatal `[ERROR] invalid thresholds file: <reason>` |
| thresholds `config_hash` | must equal `config_hash(cfg, v1_constants)` for the effective cfg (`V1_EQUIVALENT` only touches unhashed policy keys, so it never changes the hash) | fatal `[ERROR] stale calibration (hash a≠b) -- re-run calibrate_threshold.py` |
| thresholds `data_fingerprint` | optional for loading; compared after the trial loop | mismatch: `[WARN]` (section 6 step 8), not fatal. Missing key: `[WARN] thresholds has no data_fingerprint` |
| `--exclude-classes` (calibrate) | optional list of folder names; each must exist under `--data`; must not contain `static` or any `fall_*` | argparse/ValueError, exit non-zero before any processing |
| `max_fall_exclusion_frac` | float in [0, 1] | ValueError, fatal |
| `threshold_method` | in the allowed set. A named method must exist in `candidates`. `fixed` uses `fixed_threshold` ∈ [−1, 1] | ValueError at startup, fatal |
| Durations (`sub_window_sec`, `sub_hop_sec`, baseline, min/max fall, `min_trial_sec`) | floats > 0. baseline_start < baseline_end ≤ 1.0. sub_hop ≤ sub_window. min_fall ≤ max_fall ≤ WINDOW_SEC | ValueError, fatal |
| Fractions (`onset_frac`, `offset_frac`, `fall_min_coverage`) | in (0, 1] | ValueError, fatal |
| Percentiles | in (0, 100) | ValueError, fatal |
| Policies | in their allowed sets (section 7) | ValueError, fatal |
| `prefall_label` / `postfall_label` | non-empty str, must not start with "fall" | ValueError, fatal |
| Trial CSV | existing v1 rules (numeric coercion, ≥ 10 rows, quality gate) plus duration ≥ `min_trial_sec` for similarity | per-trial, see below |

Error handling per operation (logging uses the existing `print` prefixes `[INFO]`/`[WARN]`/`[ERROR]`/`[REJECTED]`/`[SAVED]` plus a new `[FLAG]`; there is no logging module in this codebase):
- Config or thresholds problems: fatal, non-zero exit, nothing written.
- Trial load, interpolation or gate failure: recoverable for the run. The existing v1 message is printed, the trial produces no windows, and the report row gets the v1 status.
- Trial too short for similarity: recoverable. `[WARN]`, status `REVIEW_TOO_SHORT`. Fall trial goes to the review path (`fall_review_policy`). Static/ADL keep their v1 windows.
- Zero-norm descriptor (cosine undefined): recoverable. `cosine` returns NaN without raising. `[WARN] <file>: NaN similarity` is printed once per trial. Coarse counts as not changed with flag `NAN_SIM`. `s_ref` NaN values are ignored by `nanmin`. If all are NaN, `sim_confirmed = False`.
- Zero baseline variance: clamped with ε = 1e-12. `[WARN]` printed and flag `BASELINE_ZERO` added.
- Unexpected exception inside the similarity stage for one trial: caught in `relabel_trial`, `[ERROR] <file> failed at stage 'similarity:<substage>': <e>`, status `ERROR_SIMILARITY`. Fall trial goes to the review path (`fall_review_policy`). Static/ADL keep their v1 windows, since similarity is report-only for them. The trial still appears in `localization_per_trial.csv` (NaN similarity columns) and in `manual_review.csv`.
- Fall exclusion above `max_fall_exclusion_frac`: recoverable, `[WARN]` in calibrate and in the pipeline; the run continues.
- No windows at all after relabeling: the existing `[ERROR] no windows produced` path, return without saving.
- No fall windows after relabeling: `[ERROR] no fall windows after similarity relabeling -- check thresholds/review list`, exit without saving the npz. Training would otherwise divide by n_pos = 0.
- Report CSV/JSON write failure: fatal (exception propagates), raised before the npz is saved so the labels are never unexplained.
- Plot failure: recoverable. `[WARN] plot failed for <file>: <e>`. CSV reports remain.
- Calibration with fewer than 3 static or fewer than 3 fall trials after the gate: fatal `[ERROR] not enough trials to calibrate`. Bootstrap resamples within each class, so it never produces a single-class resample.

Edge cases covered above: per-trial fs (89.4–90.9 Hz) and lengths of 3.97–4.09 s (segments clipped, minimum 1.0 s per side); a fall near the 2 s split (overlap_min); motion before the cue (`ONSET_AT_SEARCH_START`, `BASELINE_CONTAMINATED`); several bursts in one trial (only the contiguous run around the global peak counts, later bursts become postfall or ambiguous and are dropped by default); very long or very short segments (cap or expand); fall_sitting with weaker motion (per-subtype TPR is reported); a duplicate-timestamp trial (handled by v1 `np.unique`).

## 10. Output artifacts

Under `preprocessing/similarity_results/`:

| Path | Written by | Content |
|---|---|---|
| `SIMILARITY_DESIGN.md` | this step | this document |
| `calibration/coarse_similarity_per_trial.csv` | calibrate | trial_id, file, activity, fs, every variant × {half, overlap_min, thirds_min}, energy_log_ratio |
| `calibration/coarse_similarity_by_class.csv` | calibrate | per class × variant × statistic: n, mean, std, min, p5, p25, median, p75, max |
| `calibration/roc_auc.csv` | calibrate | variant, statistic, comparison (static_vs_fall, nonfall_vs_fall), AUC, CI low, CI high |
| `calibration/threshold_candidates.csv` | calibrate | statistic, candidate, T, in-sample TPR/FPR, LOO TPR/FPR, TPR per subtype, share below T per ADL class |
| `calibration/thresholds.json` | calibrate | the section 6 step 8 schema: candidates, loo, recommended, weak, supports_0_7, T_fine, static_energy_flag_dex, counts, predicted_status_counts, config_hash, data_fingerprint, exclude_classes, caveats |
| `calibration/fine_summary.csv` | calibrate | per class: n, share segment_found, share sim_confirmed, share r_peak ≥ static_energy_flag_dex, median/min/max of r_peak, s_ref_min, onset, offset, duration (offset − onset), median abs(onset − onset_sim), and one count column per status (`n_OK, n_PARTIAL_COARSE_ONLY, n_PARTIAL_FINE_ONLY, n_REVIEW_NO_EVENT, n_REVIEW_NO_FALL_WINDOW, n_REVIEW_TOO_SHORT, n_ERROR_SIMILARITY, n_STATIC_OK, n_STATIC_FLAGGED, n_ADL_REPORT_ONLY`) plus `n_RESCUE_SIM, n_RESCUE_ENERGY`, computed with the recommended T_coarse and default policies |
| `calibration/plots/similarity_boxplot_<variant>.png` | calibrate | per-class distributions with candidate thresholds drawn |
| `calibration/plots/roc_<variant>.png` | calibrate | static vs fall ROC with candidate operating points |
| `localization/localization_per_trial.csv` | pipeline (similarity) | trial_id, file, activity, fs, duration, s_half, s_overlap_min, s_thirds_min, s_coarse, T_coarse, coarse_changed, energy_log_ratio, r_peak, t_peak, onset, offset, onset_sim, s_ref_min, T_fine, sim_confirmed, status, flags, counts of n_fall / n_prefall / n_postfall / n_ambiguous / n_kept |
| `localization/curves.csv` | pipeline | long format: trial_id, file, activity, t_sec, r_E_dex, s_ref, s_adj |
| `localization/plots/<activity>/<file_stem>.png` | pipeline | r_E and s_ref vs time, onset/peak/offset, windows colored by role (per `plot_localization`) |
| `relabel/window_labels.csv` | pipeline | trial_id, file, activity, window_idx, start_sec, end_sec, coverage, contains_peak, role, final_label, kept |
| `relabel/relabel_summary.json` | pipeline | windows per class and role before/after, binary fall/non-fall counts, status counts per class, excluded trials, flagged trials, `excluded_frac` (fall), `threshold_method` + resolved `T_coarse`, `T_fine`, config_hash, `data_fingerprint` (stored and recomputed, plus `fingerprint_match`), `v1_equivalent`, and `similarity_by_class` (per class: n trials, median/min of s_coarse, share with coarse_changed, share with segment_found, median r_peak, median onset/offset). That last block is the ADL report-only statistics |
| `review/manual_review.csv` | pipeline | file, activity, status, flags, reason, plot path |

Training input (not under similarity_results, same layout as v1): `preprocessing/processed/v1_sim/shared_filtered/filtered_windows.npz` (X, y, trial_id, plus trial_class, window_role, window_start_sec, source_file), `windows.npz`, `manifest.json`, `fitted_transforms.npz`. The `*.npz` files are gitignored by the existing `preprocessing/processed/**/*.npz` rule.

## 11. Testability and verification

Unit tests (`python -m unittest discover -s preprocessing/similarity/tests -t preprocessing`, synthetic arrays, no files needed):
- `test_descriptors`: identical vectors give 1. Positive offset vectors give cosine > 0.95 (the documented pitfall). The trial-mean centered profile gives exactly −1. Zero norm gives NaN without raising. `z` makes the score invariant to scale and offset.
- `test_coarse`: Gaussian noise with a fixed per-subcarrier std pattern gives s_half above 0.5. Adding a 0.6 s burst with a different subcarrier pattern at 1.2 s pushes s_overlap_min below s_half and below 0.2. Short trials skip centers.
- `test_localize`: a synthetic burst at [1.0, 1.8] s gives onset and offset within ±(h + w/2) = ±0.3 s and a peak inside the burst. Pure noise gives no segment. A burst before 0.6 s raises `ONSET_AT_SEARCH_START`/`BASELINE_CONTAMINATED`. A long burst gets `OFFSET_CAPPED`, a segment of at most `max_fall_duration_sec`, and t_peak still inside F_seg, including a fixture whose peak is more than 1.5 s after the onset. Sub-window centers equal `(start_i + n_w/2)/fs` for a non-integer fs (89.4 Hz). A step offset with no fluctuation does not raise r_E (the EMA-artifact guard).
- `test_relabel`: table-driven roles for the section 7 worked example (5 fall, 3 ambiguous, 3 postfall). With `fall_min_coverage` = 0.2, a window matching both the fall and prefall rules gets `fall` (precedence). `trial_status` returns the expected status for one fixture per row 1–11 of the status table, including precedence (a too-short fall with no event → `REVIEW_TOO_SHORT`; an error → `ERROR_SIMILARITY` before any class rule), and row 12 overrides rows 5–7. `RESCUE_SIM`/`RESCUE_ENERGY` are set exactly when their criterion fires. Every flag in the closed set is produced by at least one fixture and no other flag name is ever produced. Every policy combination. Every review status follows `fall_review_policy` in both settings. Under `V1_EQUIVALENT`, the concatenated labels and trial ids of a synthetic mixed set of trials (fall OK, PARTIAL, REVIEW_NO_EVENT, REVIEW_NO_FALL_WINDOW, ERROR_SIMILARITY, static flagged, ADL) are `np.array_equal` to `[folder] * n_windows` per trial. Labels never start with "fall" for relabeled roles.
- `test_config`: each invalid value raises ValueError. A hash mismatch makes `load_thresholds` raise. Applying `V1_EQUIVALENT` does not change `config_hash`, and every `V1_EQUIVALENT` value passes `validate_config`. Missing keys raise. Changing a `HASH_KEYS` key changes the hash, and changing a policy key does not. `T_coarse` resolution follows section 6 step 9 for `auto`, `fixed` and a named method.
- `test_calibrate` (synthetic per-trial scores, no files): candidates (ii)–(iv) and Youden match hand-computed values on a small fixture. Youden is the midpoint cut (never an observed score), picks the lowest T on a fixture with two tied J maxima, and its in-sample TPR/FPR under `s < T` equal the J-maximizing pair. A score exactly equal to T counts as not changed. `data_fingerprint` is order-independent and changes when a trial or the exclude list changes. `predicted_status_counts.excluded_frac` above `max_fall_exclusion_frac` prints the WARN. LOO leaves (i) unchanged and changes (ii)/(iv) only for held-out static trials. The recommendation rule and its tie order, `weak`, and `supports_0_7` give the expected results on fixtures built to hit each branch. `T_fine` uses per-trial minima, not pooled sub-windows.

Integration (real data, skipped if `datasets/` is missing):
- `test_pipeline_compat`: `window_start_indices` matches the `make_windows` count (11) on 3 real CSVs. `process_trial` returns the same windows with and without `return_meta`, and `meta["interp"]` is strictly positive (amplitudes, not DC-removed). Under `V1_EQUIVALENT` with a synthetic thresholds dict (no calibration file needed), `relabel_trial` on those 3 real trials (at least one fall) returns windows and labels equal to the v1 windows and `[activity] * 11`.
- Manual verification for the implementer, in this order: run v1 into a temporary folder before editing it to get a reference. After the edits, run with `--labeling all_windows` and check that `X`, `y` and `trial_id` are `np.array_equal` to the reference. Run calibration, then run the similarity mode once with `--sim-v1-equivalent` into a temporary folder and check that `X`, `y` and `trial_id` are `np.array_equal` to the reference (the section 7 guarantee on all 110 trials), then run the real similarity mode. Load `v1_sim` with `split_v1.load_v1_data` (shape `(N,150,56)`, no NaN). Run `quick_check.py --data ./preprocessing/processed/v1_sim/shared_filtered --n-folds 3` as a smoke test. Spot-check about 5 localization plots per fall subtype by eye. Delete the temporary reference folder.

## 12. Assumptions, ambiguities and caveats

1. The cue at 1.00 s comes from the README. Pilot onsets (about 0.8–1.1 s) are consistent with it, but the cue timing was not checked per trial.
2. Subcarrier ordering and pilot positions were not verified. All 56 columns are kept, and no null columns were observed.
3. All numbers in sections 3–7 come from a pilot on the current 110 trials and are preliminary. The calibration outputs replace them.
4. The thresholds come from the same trials they are applied to. Static-anchored candidates and LOO reduce, but do not remove, this optimism. More recordings, especially static ones, are the real fix.
5. Evaluation comparability: the v1_sim test split excludes ambiguous and post-fall windows and possibly some REVIEW trials, so its window accuracy cannot be compared directly with v1. The trial split also changes when trials are excluded. A fair comparison should report trial-level fall detection (any window of a fall trial predicted fall) on both datasets. That belongs to ML evaluation and is out of scope here, but it should be done before claiming an improvement.
6. Removing post-fall windows means the model no longer learns that lying after a fall is a fall. This is intended for impact-based detection but is a product choice (`postfall_policy`).
7. The `target_fs_hz: 100` in `ml_model/config.py` is nominal (the grid is 90.9 Hz and is resampled to 150). It is unchanged here and only documented.
8. The `calibrate_threshold.py` LOO only refits the threshold. Descriptor choice and sub-window parameters were chosen on the same pilot data, so the reported LOO numbers are still somewhat optimistic.
9. Out of scope: repairing `inspect_trial.py`, `phase_detection_report.py` and `compare_fall_subtypes.py` (broken imports), any model change, Hampel or cutoff ablations, and regenerating the stale `phase_detection_report.csv`.

## 13. Verification pass notes

No design review existed at this pass. The draft was re-checked against the code and a fresh run over all 110 trials: 11 classes × 10 trials, 201–328 rows, 3.97–4.09 s, 50.6–80.8 packets/s, fs 89.4–90.9 Hz, 357–372 grid samples, 11 windows per trial, and the v1 npz holding X float64 (1210,150,56), y <U13, trial_id int64. All matched. Library versions matched too. Changes in this pass:
- Fixed the `make_windows` return description (it returns a tuple).
- Recorded that train/evaluate/tune_pos_weight/augment consume only `v1_split.npz` and need no change.
- `T_fine` is now a percentile of per-static-trial minima. The earlier version used pooled static sub-windows, which does not match the per-trial `s_ref_min` it is compared against.
- Added the exact `thresholds.json` schema, the explicit `HASH_KEYS` list (it now includes the calibration-percentile keys, which change thresholds), the `T_coarse` resolution rule, and the expected number of STATIC_FLAGGED trials.
- Pinned down which npz gets the extra keys, how `split_v1`/`quick_check`/`run_comparison` obtain the stratification array, `calibration/fine_summary.csv`, the ADL `similarity_by_class` block, and the `test_calibrate` tests.

## 14. Responses to design review (revision 1)

Review: `design-review.md` / `design-review.json`, verdict CHANGES_REQUESTED (0 HIGH, 4 MEDIUM, 6 NIT). All ten findings are addressed. None are backlogged or ignored. I re-checked against the code that `process_trial` reassigns `signal = remove_dc(...)`, that `main()` builds `class_counts` from per-folder `per_class_counts`, the v1 constant names, and the `DATA_PATH` layout in `ml_model/config.py`.

1. MEDIUM, v1 reproduction impossible: addressed (section 7). `prefall_policy` gains `"keep_fall"`. Every fall exclusion (`REVIEW_NO_EVENT`, `REVIEW_NO_FALL_WINDOW`, `REVIEW_TOO_SHORT`, `ERROR_SIMILARITY`, and `partial_policy: "review"`, renamed from `"exclude"`) now goes through the single `fall_review_policy`. `V1_EQUIVALENT` is defined in `config.py` (it also pins `partial_policy` and `static_flag_policy`), exposed as `--sim-v1-equivalent`, and guaranteed `np.array_equal` on X/y/trial_id against `all_windows`. Tested on synthetic trials (section 11 `test_relabel`), on 3 real trials (`test_pipeline_compat`), and on all 110 trials in manual verification.
2. MEDIUM, flag/status sets not closed: addressed (section 7). The status table is numbered, includes `ERROR_SIMILARITY` and `NO_WINDOWS`, and has explicit first-match precedence with row 12 (`REVIEW_NO_FALL_WINDOW`) evaluated last. Flags are a closed table with set-conditions. `BASELINE_ZERO` was added, and `LOW_COARSE_SIM`/`ENERGY_EVENT` are now defined as the two static-only reasons for `STATIC_FLAGGED`. I did not adopt the review's ADL-wide definitions, because they would put nearly every ADL into `manual_review.csv`. The manual-review inclusion rule is now explicit.
3. MEDIUM, Youden/operator ties: addressed (section 6 step 3). Youden is the midpoint cut maximizing J on s directly, with ties going to the lowest T. Strict `s < T` is used everywhere. Energy comparisons stay non-strict. ROC AUC is report-only.
4. MEDIUM, rescue claim vs strict T_fine: addressed with both options. (a) `PARTIAL_FINE_ONLY` = ¬coarse_changed ∧ segment_found ∧ (sim_confirmed ∨ r_peak ≥ static_energy_flag_dex), with `RESCUE_SIM`/`RESCUE_ENERGY` flags. (b) The "rescues those" wording is replaced by an honest statement. `predicted_status_counts` and `excluded_frac` go into `thresholds.json`, a `[WARN]` fires above `max_fall_exclusion_frac` (0.15, unhashed) in calibrate and the pipeline, and `fine_summary.csv` has per-class status counts. The energy rescue reuses a static-only statistic, so it adds no fall-label leakage.
5. NIT, hash signature: addressed. `config_hash(cfg, v1_constants)` is used everywhere, and the construction of `v1_constants` is spelled out (sections 6 and 9).
6. NIT, role precedence: addressed. Roles are assigned fall → prefall → postfall → ambiguous, first match wins, with a test.
7. NIT, OFFSET_CAPPED: addressed. The cap is placed around the peak, `onset' = max(onset, t_peak − D/2)`, `offset' = min(offset, onset' + D)`, with a short proof that the peak stays inside and a test.
8. NIT, units: addressed. `t_i = (start_i + n_w/2)/fs`, with n_w and n_h defined. Windows are half-open `[ws, we)`, which is intentional and explained. `fall_require_peak` uses `ws ≤ t_peak < we`.
9. NIT, data fingerprint: addressed. `data_fingerprint` and `exclude_classes` are added to `thresholds.json` and checked after the pipeline loop with a non-fatal `[WARN]`. `--exclude-classes` validation was added.
10. NIT, training/manifest ambiguities: addressed. `labeling` is derived from `PREPROCESSING_VERSION`, and `DATA_PATH` is given in full. `class_counts` comes from the final `y`, with `class_counts_by_folder` kept alongside. `meta["interp"] = signal.copy()` is taken before `remove_dc`.

