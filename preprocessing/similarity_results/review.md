# Similarity-based localization and relabeling of 4 s fall recordings (sim_v1), second pass

This pass re-reviews the opt-in `--labeling similarity` stage after the fixes for the first review (1 MEDIUM, 4 NIT). The stage computes cosine similarity between parts of each 4 s recording on a z-scored per-subcarrier temporal-std descriptor. It localizes the fall with a 0.4 s energy curve and keeps only the fall-trial windows that cover the localized segment. Since the first pass only `SIMILARITY_REPORT.md`, `preprocessing/README.md` and FEAT-004 changed. No code, config or artifact changed, confirmed by mtimes: every `.py`, `thresholds.json`, `relabel/*` and `processed/v1_sim/*` file predates the first review. All five findings are resolved.

Watch for: nothing blocking. Pre-existing unrelated working-tree changes must not be staged with this work (confirmed).

**Verdict**: APPROVED

## High-level view

The report now credits the 1210 → 964 window reduction to the energy localizer. It presents the cosine checks as validation, static QC and review triage that decide only whether a fall trial is excluded. These additions are a "Division of labor" paragraph in §1, a "Practical weight" bullet under the 0.7 verdict in §3, and a "Threshold sensitivity" table in §5. I replayed the status rules over `calibration/fine_per_trial.csv` independently and reproduced that table: 39 trials / 194 fall windows at T = 0.0588 and also with the coarse check off, and 40 / 199 at 0.7. The fine sim confirmation does not change either result. 0.7 flags 8 of 10 static trials, against 1 at the calibrated T.

The four NITs are fixed. §4 says "most" fall plots have one burst, and §1 step 3 states the 0.1 s `nonfall_max_overlap_sec` tolerance. Report §8 records the `--thresholds` default deviation from design §8 item 3. README Part 6 and report §8 now say to pass a separate `--sim-report-dir` with `--sim-v1-equivalent`.

These checks were re-run in this pass:

- The 124 unit tests pass.
- HEAD is still e52f47f and nothing is staged.
- The `processed/v1/` data files still date from 9/24. The only diff there is the pre-existing `manifest.json` edit.
- No model files changed.
- `window_counts_before_after.csv`, `thresholds.json` and the 33-row `manual_review.csv` match the report.
- The v1_sim npz loads with the seven expected keys (964 windows, 109 trials).

The core math matches design §3–§7: cosine, Youden midpoint, LOO refit, tie order, `supports_fixed`, the strict `s < T` convention, the onset/offset walk and the window-role logic. The first pass verified array equality for the `all_windows` default and for `--sim-v1-equivalent` against HEAD's v1, and it confirmed that `split_v1` loads the output. Those results still hold because no code or output has changed since.

<details>
<summary>Issues (0)</summary>

No open issues.

</details>

<details><summary>Details</summary>

### Unrelated working-tree changes

The working tree contains user changes from before this task: deleted `ml_model/experiments/stability/*` runs, `MODEL_TRAIN_SEED = 1000` in `ml_model/config.py` (in the same file as the new `PREPROCESSING_VERSION` switch), the `pos_weight_grid_search_*.csv` edits, the `processed/v1/manifest.json` edit, and untracked `v1_baseline_2026100*` folders. Their mtimes predate this task's files. When committing, stage only the similarity files. For `ml_model/config.py`, stage only the hunks you want, so the seed change is not committed along with the similarity switch.

</details>

<details>
<summary>File map</summary>

- `preprocessing/similarity_results/SIMILARITY_REPORT.md`: changed in this iteration (§1 division of labor and overlap tolerance, §2 wording, §3 practical-weight bullet, §4 "most" plots, §5 threshold sensitivity, §8 ablation and `--thresholds` notes).
- `preprocessing/README.md`: changed in this iteration (Part 6 ablation command with `--sim-report-dir`).
- `preprocessing/similarity_results/task-csi-similarity-labeling/features/FEAT-004.json`: iteration-2 findings.
- Unchanged since the first pass: `preprocessing/similarity/*.py` and tests, `preprocessing/pipeline/preprocess_pipeline_v1.py`, `ml_model/config.py`, `ml_model/split_v1.py`, `preprocessing/quick_check.py`, `preprocessing/run_comparison.py`, all calibration/localization/relabel/review artifacts, and `processed/v1_sim/`.

Full diff: `git diff` plus the untracked `preprocessing/similarity/` and `preprocessing/similarity_results/`.

</details>
