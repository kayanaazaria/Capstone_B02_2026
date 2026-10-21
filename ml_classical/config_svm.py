"""Central configuration for the classical SVM fall-detection track.

Edit everything about an SVM run here. Both train_eval_svm.py (train on the
fixed split, score it, write a report to experiments_svm/ WITHOUT exporting)
and train_export_svm.py (export a deployable NumPy artifact to
live_continuous/artifacts/) read their defaults from this file, so there is a
single place to change the dataset, hyper-parameters and operating point.

Command-line flags on either script still override these values when given, but
the intended workflow is: set it here, then just run the script with no args.
"""

from __future__ import annotations

from pathlib import Path

# Repo root = two levels up from this file (ml_classical/ -> repo root).
REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# DATA SOURCE
# ============================================================
# The SVM reuses the CNN-GRU per-trial split so the two models are judged on
# identical trials with no leakage. EXPERIMENT_DIR is the ml_model experiment
# folder that holds (or will hold) v1_split.npz + v1_scaler.joblib.
#
# If EXPERIMENT_DIR is None, the scripts fall back to the latest experiment
# under ml_model/experiments (via config.find_latest_experiment()). That helper
# only matches folders named with config.EXPERIMENT_PREFIX, so set this path
# explicitly whenever the experiment you want uses a different name.
# If the split files are missing in the chosen dir, they are regenerated with
# ml_model/split_v1.py using config.DATA_PATH as the window source.
EXPERIMENT_DIR: Path | None = (
    REPO_ROOT
    / "ml_model"
    / "experiments_ml"
    / "multi_seed_ml_15win_025_150_cutoff10_overlap05_noaug_exp_20261021_162853"
)


def _resolve_data_path() -> Path:
    """The raw windows file (filtered_windows.npz) used for the trial-grouped
    cross-validation report in train_eval_svm.py. Single source of truth is
    ml_model/config.DATA_PATH, exactly what cross_validate_svm.py reads, so the
    CV precision here is computed on the same windows as the sibling scripts."""
    import sys as _sys
    _sys.path.insert(0, str(REPO_ROOT / "ml_model"))
    from config import DATA_PATH as _DATA_PATH  # type: ignore
    return Path(_DATA_PATH)


# Resolved lazily-but-eagerly here so callers can just read cfg.DATA_PATH.
DATA_PATH: Path = _resolve_data_path()


# ============================================================
# MODEL HYPER-PARAMETERS
# ============================================================
# kernel: "rbf" or "linear".
# C:      SVM regularisation strength.
# gamma:  RBF kernel width — "scale", "auto", or a float (ignored for linear).
# class_weight: "balanced" (recommended for the fall/non-fall imbalance) or
#               "none".
# Chosen from nested CV on the temporal feature set (ml_classical/
# cross_validate_svm.py): C=2.0, gamma=0.002 was the most consistent pick
# across outer folds, giving trial-grouped CV precision ~0.90 at recall ~0.82.
# train_eval_svm.py's cross-validated report reproduces that precision for this
# exact config so it lines up with cross_validate_svm.py (~0.91) and
# compare_classical_ml.py's svm_rbf (~0.88); the single fixed-split precision it
# also prints is much lower (~0.5), which is single-split variance, not a worse
# model -- that one split caps near 0.66 precision at any threshold. The old
# C=50/gamma=0.001 was tuned for the amplitude-only features and over-fits now
# that the richer temporal features need far less regularisation.
KERNEL = "rbf"
C = 2.0
GAMMA = "0.002"
CLASS_WEIGHT = "balanced"

# Window dimensions [timesteps, channels] the model consumes, recorded in the
# exported manifest. Must match the preprocessing that produced the windows:
# ml_model/config.py PREPROCESSING_CONFIG["target_samples"] (=150) and
# MODEL_CONFIG["in_channels"] (=56). Change here if the dataset dimensions change.
INPUT_SHAPE = [150, 56]


# ============================================================
# OPERATING POINT
# ============================================================
# THRESHOLD is the probability cut used to report the "headline" metrics and,
# in train_export_svm.py, recorded in the manifest.
#
# When FIND_THRESHOLD_FOR_RECALL is True, train_eval_svm.py additionally finds
# the smallest threshold on the VALIDATION split whose fall-recall reaches
# TARGET_RECALL (fewest false positives among those), reports it, and uses it as
# the recommended operating point. The fixed THRESHOLD metrics are still shown.
# Operating threshold recorded in the exported manifest and used by the live
# per-event runtime (live_continuous/run.py, max window score per trial +
# cooldown). Chosen to MINIMISE false negatives + false positives together:
# a trial-grouped 5-fold out-of-fold per-event sweep for this config bottoms
# out at thr=0.60 (FP=4, FN=1 over 110 trials, F1=0.940). Lower thresholds add
# false alarms; higher ones start missing falls. Per-window the sweet spot is
# ~0.25, but live operates per-event, so 0.60 is the deployed value.
THRESHOLD = 0.60
# Single-split recall-driven threshold search. This is DIAGNOSTIC only: on the
# one fixed validation split it drives the threshold very low (~0.08) to hit
# recall 0.90, which floods false positives and makes the single-split
# precision look bad (~0.48). It is NOT the headline. The honest, comparable
# precision is the cross-validated one (CROSSVAL below). Left on so the recall
# trade-off on the fixed split is still visible, but read CROSSVAL for the
# precision that matches the sibling scripts.
FIND_THRESHOLD_FOR_RECALL = True
TARGET_RECALL = 0.90

# ---- Cross-validated precision report (train_eval_svm.py) ----
# When CROSSVAL is True, train_eval_svm.py ALSO runs a trial-grouped
# cross-validation for the single config set above and reports that precision as
# the HEADLINE number. It uses the same trial grouping, StratifiedKFold,
# feature extractor and Platt calibration as cross_validate_svm.py (and the same
# per-fold recall-driven threshold selection), so the precision is directly
# comparable to that script (~0.91) and to compare_classical_ml.py's svm_rbf
# (~0.88) -- unlike the single fixed-split precision, which is one noisy draw.
CROSSVAL = True
CROSSVAL_FOLDS = 5
CROSSVAL_INNER_FOLDS = 4
CROSSVAL_SPLIT_SEED = 42

# Scan these thresholds when SWEEP is True (train_eval_svm.py), so you can see
# the recall / FNR / precision trade-off across operating points.
SWEEP = True
SWEEP_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95

# Max acceptable false-negative rate for the fall class. Used only to flag
# operating points in the report (project target: FNR <= 30%).
TARGET_FNR = 0.30


# ============================================================
# OUTPUT (train_eval_svm.py)
# ============================================================
# Evaluation reports go here, one timestamped sub-folder per run. This is NOT
# live_continuous/artifacts — train_eval_svm.py never writes a deployable model.
EXPERIMENTS_SVM_DIR = REPO_ROOT / "ml_classical" / "experiments_svm"

# Prefix for each run folder: <prefix>_<YYYYmmdd_HHMMSS>.
RUN_PREFIX = "eval"

# Also save the per-window predicted probabilities (val + test) as predictions.npz
# so plots or further analysis can be done without retraining.
SAVE_PROBABILITIES = True


# ============================================================
# EXPORT (train_export_svm.py)
# ============================================================
# Artifact folder name under live_continuous/artifacts. None -> an auto name
# svm_<kernel>_<timestamp> so repeated exports never overwrite each other.
EXPORT_OUT_NAME: str | None = None
EXPORT_OUT_DIR = REPO_ROOT / "live_continuous" / "artifacts"


# ============================================================
# REPRODUCIBILITY
# ============================================================
# random_state handed to sklearn's SVC. Kept fixed so repeated runs on the same
# split and hyper-parameters are deterministic.
RANDOM_STATE = 2026


def resolve_experiment_dir() -> Path:
    """Return the experiment dir to use, falling back to the latest CNN-GRU one.

    Importing config lazily keeps this module cheap to import and avoids a hard
    dependency on ml_model when EXPERIMENT_DIR is set explicitly.
    """
    if EXPERIMENT_DIR is not None:
        return Path(EXPERIMENT_DIR)

    import sys

    sys.path.insert(0, str(REPO_ROOT / "ml_model"))
    from config import find_latest_experiment  # type: ignore

    return find_latest_experiment()
