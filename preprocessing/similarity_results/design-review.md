# Design Review (revision 2): SIMILARITY_DESIGN.md

Verdict: APPROVED (0 HIGH, 0 MEDIUM, 6 NIT)

All ten findings from the revision-1 review are resolved in the document:
- V1_EQUIVALENT and `--sim-v1-equivalent` are defined, with an `np.array_equal` guarantee.
- The status and flag sets are closed and have precedence rules.
- The Youden midpoint rule and the strict `s < T` convention are defined.
- The energy rescue (`RESCUE_ENERGY`) is added, along with `predicted_status_counts`, `excluded_frac` and its WARN.
- The hash signature is unified.
- Role precedence is defined.
- The peak-preserving cap has a proof.
- Units and half-open intervals are fixed.
- `data_fingerprint` is added.
- The training and manifest details are pinned down.

I re-checked the integration points against the code and independently reproduced the key pilot numbers. The design is grounded in the real data. It names the exact production point for windows and labels. It explains the raw-cosine trap and uses a subcarrier-centered descriptor. It fully specifies localization, calibration and the labeling rules for every case, and it keeps v1 behavior behind the default flag. The remaining items are small and can be resolved during implementation without guessing at intent.

## Findings

### 1. NIT: The `thr` dict contract is not defined (sections 7, 8, 11)
`trial_status(..., thr, cfg)`, `relabel_trial(..., cfg, thr)` and `load_thresholds(...) -> dict` all pass `thr` around, but its keys are never listed. It has three producers: `load_thresholds`, calibrate (which builds `thr` in memory before `thresholds.json` exists), and the "synthetic thresholds dict" in `test_pipeline_compat`. Each could choose different key names.
Fix: state in section 8:
```python
# returned by relabel.load_thresholds and built in-memory by calibrate / tests
thr = {"T_coarse": float, "threshold_method": str, "T_fine": float,
       "static_energy_flag_dex": float, "config_hash": str,
       "data_fingerprint": str | None, "exclude_classes": list[str]}
```

### 2. NIT: `validate_config` needs WINDOW_SEC, but `config.py` must not import v1 (sections 8, 9)
Section 9 requires `max_fall_duration_sec ≤ WINDOW_SEC`. The signature is `validate_config(cfg)`, and `similarity/config.py` "never imports v1".
Fix: use `validate_config(cfg, v1_constants)`, the same `v1_constants` dict passed to `config_hash`, and check `cfg["max_fall_duration_sec"] <= v1_constants["WINDOW_SEC"]`.

### 3. NIT: The unittest discover command fails without `tests/__init__.py` (sections 8, 11)
`python -m unittest discover -s preprocessing/similarity/tests -t preprocessing` raises "Start directory is not importable" when `-s` differs from `-t` and the start directory has no `__init__.py`. The file table lists only `tests/test_*.py`. Also, `test_pipeline_compat` imports `preprocess_pipeline_v1`, and it is not stated how that import resolves.
Fix: add `preprocessing/similarity/tests/__init__.py` (empty) to the file table. State that `test_pipeline_compat` inserts `Path(__file__).resolve().parents[2] / "pipeline"` into `sys.path` before importing v1, the same mechanism calibrate uses.

### 4. NIT: Short-segment expansion is ambiguous (section 5 step 6)
"Expand symmetrically around t_peak to d" has two possible readings. The new segment could be `[t_peak − d/2, t_peak + d/2]`, which can drop part of the original segment when it is off-center. Or it could be the union of that interval with the original segment.
Fix: `onset' = max(0, min(onset, t_peak − d/2))`, `offset' = min(T/fs, max(offset, t_peak + d/2))`. This keeps the original segment and makes the duration ≥ d whenever no clipping occurs.

### 5. NIT: The offset hold rule is unspecified at the end of the curve (section 5 step 5)
It is not stated what happens when r_E drops below `level_off` but fewer than 3 hops remain before the last center.
Fix: "If the below-level run reaches the last center before 3 consecutive hops have accumulated, treat it as held: offset = t_{j−1}." Alternatively, if this case should count as "never stays low", say so. Either way, add one test fixture for it.

### 6. NIT: Calibrate cannot mirror a pipeline `--exclude-classes fall_*` run (sections 6, 9)
v1 already supports `--exclude-classes`, and its docstring example is `fall_sitting`. In similarity mode with that flag, the pipeline fingerprint excludes fall_sitting, but calibrate refuses to exclude `fall_*` classes. The result is a permanent fingerprint `[WARN]` that no calibration run can clear.
Fix (pick one and state it):
- (a) Allow `fall_*` in calibrate's `--exclude-classes`, keep refusing `static`, and require at least 3 remaining fall trials.
- (b) Document that a fingerprint WARN is expected when the pipeline excludes a fall subtype, because static-anchored thresholds do not depend on it.

## Verified Assumptions
- `datasets/` has 11 class folders with 10 CSVs each (110 trials). I listed them on this machine.
- The real packet rate is 50.5–80.8 packets/s, median 73.8. I recomputed it as `n_real_samples / (len(signal)/fs)` using v1 `load_trial` and `interpolate_trial`. The design says 50.6–80.8, median about 73.
- I reproduced the pilot Vb numbers with v1 `remove_dc` + `butterworth_lpf` followed by `cos(z(std_t F[P]), z(std_t F[Q]))`:
  - Static `s_half` median is 0.60, matching the design's 0.60.
  - Static `s_overlap_min` minimum is 0.09, matching the design's static_p5 of 0.089.
  - Fall `s_half` medians range from −0.13 to 0.21, matching the design's −0.10 to 0.24.
  - Fall `s_overlap_min` medians range from −0.29 to −0.15. ADL medians also fall below static (for example walk −0.25 and sit_down −0.26), which supports the design's statement that the coarse check detects change, not falls.
- `process_trial(path, activity, verbose=False)` returns a plain list, and every early return is `[]`. `signal = remove_dc(signal, fs)` reassigns the interpolated array, so the design's `meta["interp"] = signal.copy()` before that line is necessary and correct.
- `make_windows` returns `(windows, len(windows), 0)` with `win_len = int(1.5·fs)` and `stride = int(0.25·fs)`. It returns no start indices, so the proposed `window_start_indices` helper is needed.
- In `main()`:
  - Labels are assigned as `[activity] * len(windows)`.
  - `trial_counter` increments once per CSV, including rejected ones.
  - The output is `np.savez(filtered_windows.npz, X, y, trial_id)`.
  - `per_class_counts` is per folder and goes into the manifest as `class_counts`.
  - The manifest has `pipeline_version: "v1"`, `active_phase_selection: False` and `window_selection: "all_sliding_windows"`.
  - `--exclude-classes` already exists.
- `ml_model/split_v1.py`:
  - `load_v1_data(data_path)` uses `np.load(..., allow_pickle=True)` and returns a 3-tuple.
  - `prepare_and_split_data(experiment_dir, data_path=DATA_PATH, ...)` has `data_path` in scope, so the second `np.load(data_path)` is feasible.
  - Trial labels are computed as `y_binary[trial_ids == trial][0]`.
- `ml_model/config.py`:
  - `BASE_DIR = Path(__file__).resolve().parent`.
  - `DATA_PATH` is hard-coded to `processed/v1/shared_filtered/filtered_windows.npz`.
  - `PREPROCESSING_CONFIG["version"] = "v1"` and `target_fs_hz: 100`.
  - The file has uncommitted local edits (git status shows `M`).
- `quick_check.py` and `run_comparison.py` both compute trial labels as `y[trial_ids == tid][0]`. Their `merge_fall_subtypes` checks the prefix `"fall"`. `quick_check` stratifies on `y_merged = to_binary(y)` and takes `--data <shared_filtered>` and `--n-folds`.
- I checked the worked example (F_seg = [0.9, 2.0], t_peak = 1.3, fs 90.9) against the cov, peak, prefall and postfall rules. The result is 5 fall, 3 ambiguous (starts 0.0, 1.45, 1.69) and 3 postfall (starts 1.94, 2.18, 2.42).
- The last window ends at 2.42 + 1.496 = 3.92 s, which is no later than the shortest trial (3.97 s), so there are 11 windows in every class.
- The math checks out:
  - V0 trial-mean centering gives −1.
  - 0.3 dex is a 2× variance ratio.
  - The OFFSET_CAPPED proof keeps t_peak inside the segment.
  - V1_EQUIVALENT only touches unhashed keys.

## Unverified / Wrong Assumptions
- I did not verify the AUC values, the V0/Va/Vc/Vd/Ve medians, the r_E and s_ref pilot hints, or the expected TPR/FPR table. I only re-derived the Vb coarse medians and the static minimum. The design says calibrate is the source of truth.
- I did not verify that the `phase_detection_report.py`, `inspect_trial.py` and `compare_fall_subtypes.py` imports fail, or that `train_v1`, `evaluate_v1` and `augment` read only `v1_split.npz`. Neither affects correctness here.
- Two items cannot be verified from the repo, and the design already says so: subcarrier ordering and pilot positions, and the per-trial cue timing at 1.00 s.
- No assumption was found to be wrong.
