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
    / "experiments"
    / "dataset_15win_025_150_cutoff10_overlap05_exp_20261017_110535"
)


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
# across outer folds, giving precision ~0.91 at recall ~0.82. The old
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
THRESHOLD = 0.5
FIND_THRESHOLD_FOR_RECALL = True
TARGET_RECALL = 0.90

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
