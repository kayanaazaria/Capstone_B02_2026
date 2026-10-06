# Preprocessing — WiFi CSI Fall Detection (P2)

Turns raw per-trial CSI captures (from `csi_logger_headless.py`) into windowed `[150, k]` arrays ready for the 1D-CNN+GRU model, and provides tooling to validate and compare preprocessing choices before committing to one. See `docs/interfaces.md` for the exact data contract this stage produces for P3.

## Folder structure
 
```
preprocessing/
├── README.md
├── pipeline
│   ├── preprocess_pipeline_v1.py
│   ├── inspect_trial.py
│   └── preprocess_pipeline_v1_1 ... v1_5.py
├── quick_check.py
├── quick_check_results/              # logged JSON per version, not code
│   ├── v1.json
│   └── v1_1.json
├── run_comparison.py
└── feature_selection/
    ├── __init__.py
    ├── config.py                     # shared K=12, single source of truth
    ├── base.py                       # interface ONLY, no concrete methods
    ├── p1_methods/
    │   ├── __init__.py
    │   ├── mutual_information.py
    │   ├── rfe.py
    │   └── random_forest.py
    ├── p2_methods/
    │   ├── __init__.py
    │   ├── pca.py
    │   ├── ica.py
    │   └── manual_variance.py
    └── comparison_results/           # logged JSON per bake-off run, not code
```
 
`__init__.py` files are empty — their presence is what marks each folder as an importable Python package (e.g. `from feature_selection.p1_methods.rfe import RFESelector`), not their contents.


## Files

| File | Purpose |
|---|---|
| `pipeline/preprocess_pipeline_v1.py` | The pipeline — raw trial CSVs → windowed, PCA-reduced, scaled arrays |
| `pipeline/inspect_trial.py` | Visual inspector — plots one trial through every stage to sanity-check by eye |
| `quick_check.py` | Fast logistic-regression sanity check for a single pipeline version (v1, v1.1, ...) |
| `feature_selection/config.py` | Single source of truth for `k` (currently 12) |
| `feature_selection/base.py` | Shared `FeatureSelector` interface + PCA reference implementation |
| `fefeature_selection/p1_methods/*.py, p2_methods/*.py` | Candidate methods (P1: MI + RF + RFE; P2: PCA + ICA + manual variance) |
| `run_comparison.py` | Shared harness — fairly compares all 6 feature-selection methods |
| `quick_check/`, `feature_selection/comparison_results/` | Logged results per version/method, for the ablation table |

---

## Part 1 — Pipeline

### Order (locked)

```
load + type-cast (numeric coercion, drop unusable rows)
  -> interpolate onto uniform time grid (using real seq/timestamp_us, not row count)
  -> DC removal (per subcarrier)
  -> Butterworth LPF (order 4, 20Hz cutoff)          [Hampel filter deferred to v1.1]
  -> windowing (1.5s window, 0.25s stride, resampled to 150 samples)
  -> [shared checkpoint saved here, for the feature-selection bake-off]
  -> PCA (fit once, all classes combined, k=12)       [default; see Part 3 for alternatives]
  -> StandardScaler (fit once)
  -> shape assertion: every window is exactly [150, k]
```

### Locked config

- Trial capture duration: **4.0s**, cue-based protocol (fixed "go" cue at t=1.00s, same offset every trial)
- Model window: **1.5s**, stride **0.25s** (83.3% overlap) → **11 windows per trial**
- Butterworth: order 4, cutoff 20Hz (may be revisited in a cutoff sweep)
- `k=12`, centralized in `feature_selection/config.py` — change it there, not per-script
- Sample rate measured per-trial from real timestamps, never assumed fixed

### Classes

`walk, bend, squat, sit, static, fall_forward, fall_backward, fall_sideways, fall_sitting` — fall subtypes are merged to a single `fall` label for the primary recall metric (done automatically in `quick_check.py`/`run_comparison.py`), while subtype-level breakdown stays available in the raw dataset for later error analysis.

### Step by step: how to run it

1. **Collect a real dataset** with `csi_logger_headless.py` (see that script's own README/docstring for the cue protocol and keybindings).
2. **Run the pipeline:** (from root)
   ```bash
   python preprocessing/pipeline/preprocess_pipeline_v1.py --data ./datasets --out ./preprocessing/processed/v1 --k 12 --verbose
   ```
   Drop `--verbose` once you trust a given dataset — it's chatty, meant for validation, not routine runs.
3. **Inspect a few trials visually before trusting any numbers:**
   ```bash
   python inspect_trial.py --file datasets/fall_forward/csi_fall_forward_001_143201.csv
   ```
   Confirms interpolation preserves real points and the fall transient survives filtering. Do this on at least one trial per class the first time you run real data through — numbers can hide a bug that's obvious on sight.
4. **Run the quick-check** (Part 2) before moving to the next ablation version.

### Reading `--verbose` diagnostics

| Line | Good | Bad |
|---|---|---|
| `load: N rows` | Matches expected row count for a 4s trial | Way fewer → check the raw CSV |
| `interp: ... identity_err=X` | Small, same order of magnitude as signal noise | `[WARN]` fires automatically above threshold — but **don't expect near-zero**; some round-trip error is normal even for correct interpolation (grid points rarely land exactly on real timestamps). Only a gross jump signals a real bug (wrong axis, unit mismatch). |
| `DC removal: max residual mean` | ~0.0000 | Non-zero → wrong axis |
| `filter: energy X -> Y` | Y < X | `[WARN]` fires if energy increases — cutoff/fs mismatch, shouldn't happen for a low-pass filter |
| `windowing: N windows` | 11 per trial (given current config) | Fewer → that trial's real sample rate came out lower than expected |
| `[ERROR] <file> failed at stage '<stage>'` | — | Names exact file + stage; that trial is skipped, others continue — one bad file never silently corrupts or crashes the whole run |

### Notes on specific design choices

- **No padding.** If a trial's recording is interrupted or drops packets, the saved CSV has fewer real rows than expected — never filled with duplicated frames. Gaps are left for the interpolation step to handle using real `seq`/`timestamp_us`, not hidden.
- **Statistics (mean/variance/energy/kurtosis) are NOT fed to the model.** They collapse the time axis, which conflicts with the GRU's job of learning temporal dynamics. They exist only as an alternate quick-check comparison — see Part 2.

---

## Part 2 — Quick-check (single version)

### What it is and isn't

A **fast proxy**, not the real evaluation — that's the 1D-CNN+GRU. It exists to catch obviously bad preprocessing choices before spending time on a full training run. Fits a plain logistic regression on the PCA+scaled windows and reports fall-class recall against your FNR ≤ 30% target (recall ≥ 0.70).

### Why trial-level split, not window-level

With 83% overlap between consecutive windows, a random window-level split lets near-duplicate windows from the same trial land in both train and test — this **inflates the score without meaning anything**. Concrete example from testing this tool: the same dataset scored **0.788 accuracy under a (buggy) window-level split, and 0.545 under a correct trial-level split** — the gap was pure leakage, not signal. `quick_check.py` always splits by trial.

### Why k-fold, not a single split

A single train/test split is noisy, especially with modest trial counts — one unusual trial landing in the test set can swing the score substantially, in either direction. `quick_check.py` runs `--n-folds` (default 5) trial-level stratified folds and reports **mean ± std**, not a single number.

### How to actually compare two versions — read this before drawing conclusions

**Don't just compare mean scores. Check whether the std ranges overlap.**

If v1's fall recall is `0.72 ± 0.09` and v1.1's is `0.75 ± 0.08`, that is **not** a confident win for v1.1 — the ranges overlap substantially, and the difference is plausibly just noise. Only treat one version as meaningfully better than another when the gap is large relative to both stds — and if you're not sure, that's a signal to gather more data or accept the two versions as practically equivalent rather than picking one on a coin-flip-sized difference.

### Usage

```bash
python quick_check.py --data ./processed/v1 --out ./quick_check/v1.json
python quick_check.py --data ./processed/v1_1 --out ./quick_check/v1_1.json --n-folds 5
```

Use `--n-folds 2` or `3` for pilot-sized data (a `[WARN]` fires automatically if trial counts are too thin for the requested fold count — that's a sign to treat results as a mechanism check only, not a real decision).

---

## Part 3 — Feature-selection bake-off (6 methods)

### The two families

- **Extraction** — build new combined values from all subcarriers (PCA, ICA)
- **Selection** — pick a subset of the original 56 subcarriers, keep full time resolution for those (Mutual Information, RFE, Random Forest importance, manual variance)

### The 6 methods and why

| Owner | Method | Family | Why |
|---|---|---|---|
| P2 | PCA | Extraction, unsupervised | Baseline — matches your reference literature, tests whether label-aware methods even help |
| P2 | ICA | Extraction, unsupervised | Different assumption than PCA (independent sources vs. orthogonal variance) — plausible fit since CSI amplitude likely mixes independent physical sources (motion, ambient reflection, noise) |
| P2 | Manual variance | Selection, unsupervised heuristic | The baseline every "smarter" method should beat. If a supervised method can't outperform "keep the highest-variance subcarriers," that's a real, reportable finding |
| P1 | Mutual Information | Selection, supervised | Cheapest supervised method — scores each subcarrier's individual relevance to the label |
| P1 | RFE | Selection, supervised | Captures subcarrier interactions MI misses, higher compute cost |
| P1 | Random Forest importance | Selection, supervised | Another interaction-aware ranking, cheaper than RFE |

**LDA was considered and rejected** — it caps at `n_classes − 1` components. With merged labels (6 classes: walk/bend/squat/sit/static/fall), that's a hard ceiling of 5 — under the fixed `k=12`, so it can't participate in a fair comparison. ICA replaces it.

**MI, RFE, and Random Forest all use the same collapse-to-fit pattern**: since these are supervised subset-selection methods, they can't directly rank a `[150,56]` time series against a label, so each first collapses the time axis to one scalar per subcarrier (summed energy) purely to compute the ranking — the actual `transform()` then slices the *full* 150-sample time series for whichever k subcarriers were selected, never the collapsed scalar itself.

### Fairness requirements — all three must hold or the comparison means nothing

1. **Same k across all 6 methods** — fixed at `feature_selection/config.py`'s `K=12`. Don't sweep k per-method during the bake-off; that's 6x the work for no benefit until a winner is known. The k-sweep happens once, after, on the winner only.
2. **Same input data** — every method fits/transforms against the exact same `shared_filtered/filtered_windows.npz` checkpoint the pipeline exports, not independently re-derived data.
3. **Same split(s)** — `run_comparison.py` generates one set of k-fold splits and reuses them identically across all 6 methods (a paired comparison design), never a fresh random split per method.

### The interface every method implements

```python
class FeatureSelector:
    k: int = K
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """X: [N,150,56] TRAINING windows only. y: [N] labels.
        Unsupervised methods (PCA, ICA, manual variance) may ignore y."""
    def transform(self, window: np.ndarray) -> np.ndarray:
        """window: [150,56] -> [150,k]. Called on train AND test windows."""
```

To add a method: copy any `p1_methods/` or `p2_methods/` file's shape, implement `fit`/`transform`, add one line to `run_comparison.py`'s `REGISTRY` dict.

### Usage

```bash
python run_comparison.py --data ./processed/v1/shared_filtered --n-folds 5 --out ./feature_selection/comparison_results/run1.json
```

### ICA instability — a real example from testing this tool

On a small pilot dataset, ICA's fall-recall swung **0.55 → 0.91 → 0.55** across 3 folds (mean `0.61 ± 0.23`), while PCA stayed stable (`0.76 ± 0.04`). A single-split comparison would have hidden this entirely — depending on which split you happened to run, ICA could have looked like the best method or the worst. This is exactly why k-fold matters more here than almost anywhere else in the pipeline: methods can differ not just in average performance but in **reliability**, and reliability is invisible without multiple folds.

---

## Part 4 — How much data is actually needed

There's no universal number, but folds need enough trials per class to not be nearly empty:

- **Meaningful 5-fold CV**: aim for **at least ~15–20 trials per class**.
- Given 4 fall subtypes: **~15/subtype × 4 = 60 fall trials**, plus **~15–20 × 5 ADL classes = 75–100 ADL trials** → **roughly 135–160 trials total** as a real target.
- If time is short, prioritize the **merged** `fall` count over per-subtype balance — the primary metric only needs the merged class well-represented; subtype breakdowns are secondary and can tolerate being thinner.
- A **~45-trial pilot (5/class)** is enough to validate that the whole chain works mechanically — it is explicitly **not** enough to trust any winner it produces, from either the ablation series or the feature-selection bake-off.

---

## Part 5 — Logistic regression vs. the real model: what transfers and what doesn't

Logistic regression tests whether the reduced representation is **linearly** separable. CNN+GRU is a much more powerful nonlinear model — the ranking between methods **can genuinely flip** between the two, especially among close contenders.

**What transfers reliably:** near-chance performance under logistic regression → the representation likely destroyed real information → will almost certainly still perform poorly under CNN+GRU. No amount of nonlinear modeling recovers information that's gone.

**What does NOT transfer reliably:** fine-grained ranking among methods that all score reasonably close to each other. A small logistic-regression-measured gap is not trustworthy evidence of which one is actually better for the real model.

### Recommended process

1. Run the k-fold logistic regression bake-off on your **real** dataset (not the pilot) → eliminate clearly weak/unreliable methods (see the ICA example above for what "unreliable" looks like).
2. **Shortlist the top 2–3 methods** — do not force a single winner out of a proxy metric that can't reliably distinguish close contenders.
3. Hand P3 the shortlist (2–3 processed datasets), not one locked config.
4. P3 runs short/abbreviated training passes (not full convergence) on each shortlisted candidate early in their model work, and picks the final winner based on actual CNN+GRU validation performance.
5. This is bounded — 2–3 candidates, not all 6 — so it fits inside the existing Oct 3–6 window without threatening the Oct 23 or Nov 6 deadlines.

---

## Part 6 — Similarity-based labeling

Plain v1 labels all 11 windows of a 4 s fall recording as fall, although the fall itself lasts about 1 s and the rest is pre-fall standing or post-fall lying. The optional similarity stage (`similarity/`) compares parts of each recording with cosine similarity on the per-subcarrier temporal std of the filtered CSI, localizes the fall segment, and keeps only the windows that cover it. Static and ADL recordings keep all their windows. The default `--labeling all_windows` is unchanged v1.

```bash
# 1. Calibrate the thresholds on the dataset (writes similarity_results/calibration/thresholds.json)
python preprocessing/similarity/calibrate_threshold.py --data ./datasets --out ./preprocessing/similarity_results/calibration

# 2. Run the pipeline with similarity labeling (reports go to similarity_results/localization, relabel, review)
python preprocessing/pipeline/preprocess_pipeline_v1.py --data ./datasets --out ./preprocessing/processed/v1_sim --k 12 --labeling similarity
```

- `processed/v1_sim/shared_filtered/filtered_windows.npz` has the usual `X`, `y`, `trial_id` plus `trial_class`, `window_role`, `window_start_sec` and `source_file`. The window counts before and after relabeling are in `similarity_results/relabel/window_counts_before_after.csv`, and trials to look at by hand are in `similarity_results/review/manual_review.csv`.
- To train on it, set `PREPROCESSING_VERSION = "v1_sim"` in `ml_model/config.py` (default `"v1"`). `split_v1.py`, `quick_check.py` and `run_comparison.py` stratify trials on `trial_class` when it is present.
- `--sim-v1-equivalent` runs the similarity stage but keeps every window with its folder label. Its arrays must equal plain v1, so it is a sanity check and an ablation baseline. Give it its own output and report folders, otherwise it overwrites the `similarity_results/{localization,relabel,review}` reports of the real run:

  ```bash
  python preprocessing/pipeline/preprocess_pipeline_v1.py --data ./datasets --out <tmp> --k 12 --labeling similarity --sim-v1-equivalent --sim-report-dir <tmp_reports>
  ```
- Re-run the calibration whenever data is added or processing parameters change: the pipeline stops on a stale config hash and warns when the dataset fingerprint differs.
- Method, threshold choice (including the check of the 0.7 starting value) and results: `similarity_results/SIMILARITY_REPORT.md`. Design: `similarity_results/SIMILARITY_DESIGN.md`.

---

## Open items / not yet done

- **Hampel filter** — deferred to v1.1, to be quick-checked against this baseline
- **P1's RFE and Random Forest methods** — not yet implemented (Mutual Information is the working template)
- **Butterworth cutoff sweep** and **k sweep** — not yet run; k sweep specifically waits until the feature-selection winner is known
- **sklearn ↔ manual-numpy equivalence check** for OPi deployment — required before P1 wires this into live inference (`docs/interfaces.md` §5), not yet done
- **Real-dataset k-fold bake-off** — everything above has only been validated mechanically on synthetic/pilot data; the actual winner decision waits for the Sep 20–26 collection

## Versioning

Each ablation (v1.1, v1.2, ...) and each feature-selection run gets its own tag/commit and its own logged result JSON, so every score is traceable to the exact config that produced it. Once a config wins — with the caveats above properly applied, not just the highest mean — it's locked as `processed/locked/`. See `docs/GITHUB_WORKFLOW.md` for the tagging convention.