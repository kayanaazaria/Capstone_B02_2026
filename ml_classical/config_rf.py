"""Central configuration for the classical Random Forest fall-detection track.

Mirror of config_svm.py for a RandomForest classifier. Both train_eval_rf.py
(train on the fixed split, score it, write a report to experiments_rf/ WITHOUT
exporting) and train_export_rf.py (export a deployable NumPy artifact to
live_continuous/artifacts/) read their defaults from this file.

Like the SVM track, the RF reuses the CNN-GRU per-trial split so the two models
are judged on identical trials with no leakage, and consumes the SAME 784
deployment features (live_continuous.features) that run on the Orange Pi.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# DATA SOURCE
# ============================================================
# ml_model experiment folder holding v1_split.npz + v1_scaler.joblib. Points to
# the all_rooms 3-seed experiment so RF trains on exactly the same split as the
# SVM and CNN-GRU. If split files are missing, regenerate with split_v1.py.
EXPERIMENT_DIR: Path | None = (
    REPO_ROOT
    / "ml_model"
    / "experiments_ml"
    / "multi_seed_ml_15win_025_150_cutoff10_overlap05_noaug_exp_20261021_162853"
)


def _resolve_data_path() -> Path:
    import sys as _sys
    _sys.path.insert(0, str(REPO_ROOT / "ml_model"))
    from config import DATA_PATH as _DATA_PATH  # type: ignore
    return Path(_DATA_PATH)


DATA_PATH: Path = _resolve_data_path()


# ============================================================
# MODEL HYPER-PARAMETERS
# ============================================================
# Matches compare_classical_ml.py's random_forest so the numbers line up:
# n_estimators=300, class_weight="balanced". Other sklearn defaults kept.
N_ESTIMATORS = 300
MAX_DEPTH: int | None = None          # None = grow until pure / min_samples
MIN_SAMPLES_LEAF = 1
CLASS_WEIGHT = "balanced"
MAX_FEATURES = "sqrt"                  # sklearn RF default

INPUT_SHAPE = [150, 56]


# ============================================================
# OPERATING POINT
# ============================================================
# Probability threshold used for headline metrics and recorded in the manifest.
# The live runtime decides per-event (max window prob per trial + cooldown).
# 0.50 is the natural RF operating point; a trial-grouped CV sweep in
# train_eval_rf.py shows the recall/FP trade-off across thresholds.
THRESHOLD = 0.50
FIND_THRESHOLD_FOR_RECALL = True
TARGET_RECALL = 0.90

# ---- Cross-validated report (train_eval_rf.py) ----
CROSSVAL = True
CROSSVAL_FOLDS = 5
CROSSVAL_SPLIT_SEED = 42

SWEEP = True
SWEEP_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95

TARGET_FNR = 0.30


# ============================================================
# OUTPUT (train_eval_rf.py)
# ============================================================
EXPERIMENTS_RF_DIR = REPO_ROOT / "ml_classical" / "experiments_rf"
RUN_PREFIX = "eval"
SAVE_PROBABILITIES = True


# ============================================================
# EXPORT (train_export_rf.py)
# ============================================================
EXPORT_OUT_NAME: str | None = None
EXPORT_OUT_DIR = REPO_ROOT / "live_continuous" / "artifacts"


# ============================================================
# REPRODUCIBILITY
# ============================================================
RANDOM_STATE = 2026


def resolve_experiment_dir() -> Path:
    if EXPERIMENT_DIR is not None:
        return Path(EXPERIMENT_DIR)
    import sys
    sys.path.insert(0, str(REPO_ROOT / "ml_model"))
    from config import find_latest_experiment  # type: ignore
    return find_latest_experiment()
