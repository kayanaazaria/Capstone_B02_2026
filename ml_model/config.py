from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Preprocessing output folder under preprocessing/processed/.
# Set to "v1_sim" to train on similarity-relabeled windows.
PREPROCESSING_VERSION = "v1_sim"

DATA_PATH = (
    BASE_DIR
    / ".."
    / "preprocessing"
    / "processed"
    / PREPROCESSING_VERSION
    / "shared_filtered"
    / "filtered_windows.npz"
)

EXPERIMENTS_DIR = BASE_DIR / "experiments"


# ============================================================
# EXPERIMENT
# ============================================================

EXPERIMENT_PREFIX = "v1_baseline"


# ============================================================
# DATA SPLIT
# ============================================================

SPLIT_CONFIG = {
    "val_size": 0.15,
    "test_size": 0.15,
}


# ============================================================
# MODEL
# ============================================================

MODEL_CONFIG = {
    "type": "CNN1D_GRU",
    "in_channels": 56,

    "conv_channels": [64, 128],
    "kernel_sizes": [5, 3],
    "pooling": [2, 2],

    "gru_hidden_size": 64,
    "gru_num_layers": 1,
    "bidirectional": False,

    "fc_hidden_size": 32,
    "dropout_rate": 0.3,
}


# ============================================================
# TRAINING
# ============================================================

TRAINING_CONFIG = {
    "batch_size": 64,
    "epochs": 30,
    "optimizer": "AdamW",
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "loss": "BCEWithLogitsLoss",
    "scheduler": "CosineAnnealingLR",

    "augmentation": False,
    "classification_threshold": 0.5,
    "pos_weight_multiplier": 1.0,

    "fall_oversample_factor": 1.0,
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

# Kunci pembagian data agar distribusi train/val/test konsisten
DATA_SPLIT_SEED = 42  

# Biarkan inisialisasi bobot PyTorch acak (atau atur via loop)
MODEL_TRAIN_SEED = 12345

# ============================================================
# PREPROCESSING SNAPSHOT
# ============================================================
# These values describe the locked v1 preprocessing.
# The actual preprocessing implementation remains the source
# of truth. These values are recorded in config.json so each
# ML experiment documents which preprocessing version it used.

PREPROCESSING_CONFIG = {
    "version": PREPROCESSING_VERSION,
    "labeling": (
        "similarity" if PREPROCESSING_VERSION == "v1_sim" else "all_windows"
    ),
    "target_fs_hz": 100,
    "dc_ema_tau_sec": 3.0,
    "butterworth_order": 4,
    "butterworth_cutoff_hz": 20.0,
    "window_sec": 1.5,
    "stride_sec": 0.25,
    "target_samples": 150,
    "quality_gate": {
        "max_duration_sec": 6.0,
        "min_real_samples_per_sec": 30,
    },
    "active_phase_detection": False,
    "pca": False,
}


# ============================================================
# REPRESENTATION / NORMALIZATION
# ============================================================

REPRESENTATION_CONFIG = {
    "type": "filtered_csi",
    "pca_components": None,
}

NORMALIZATION_CONFIG = {
    "type": "StandardScaler",
    "fit_on": "training_set_only",
    "per_channel": True,
}


def create_experiment_dir():
    """Create a new unique experiment directory."""
    EXPERIMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{EXPERIMENT_PREFIX}_{timestamp}"

    experiment_dir = EXPERIMENTS_DIR / base_name

    counter = 1
    while experiment_dir.exists():
        experiment_dir = EXPERIMENTS_DIR / f"{base_name}_{counter:02d}"
        counter += 1

    experiment_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return experiment_dir


def find_latest_experiment():
    """Find the latest v1 baseline experiment."""
    if not EXPERIMENTS_DIR.exists():
        raise FileNotFoundError(
            "No experiments directory found. Run train_v1.py "
            "or run_experiment.py first."
        )

    experiments = sorted(
        [
            p
            for p in EXPERIMENTS_DIR.iterdir()
            if p.is_dir()
            and p.name.startswith(f"{EXPERIMENT_PREFIX}_")
        ],
        key=lambda p: p.name,
    )

    if not experiments:
        raise FileNotFoundError(
            "No v1 baseline experiment found."
        )

    return experiments[-1]


def create_base_config(experiment_dir):
    """Create the configuration snapshot for one experiment."""
    config = {
        "experiment_name": experiment_dir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),

        "data": {
            "source": str(DATA_PATH),
            "input_shape": [150, 56],
            "num_channels": 56,
            "num_timesteps": 150,
            "binary_classification": True,
            "label_rule": "fall_* -> 1, everything else -> 0",
        },

        "preprocessing": deepcopy(PREPROCESSING_CONFIG),

        "representation": deepcopy(REPRESENTATION_CONFIG),

        "normalization": deepcopy(NORMALIZATION_CONFIG),

        "model": deepcopy(MODEL_CONFIG),

        "training": {
            **deepcopy(TRAINING_CONFIG),
            "random_seed": MODEL_TRAIN_SEED,
            "pos_weight": None,
        },
        "split": {
            **deepcopy(SPLIT_CONFIG),
            "random_state": DATA_SPLIT_SEED,
        },

        "results": {
            "best_epoch": None,
            "best_val_loss": None,
        },
    }

    return config


def save_config(config, experiment_dir):
    """Save the experiment configuration."""
    config_path = experiment_dir / "config.json"

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            config,
            f,
            indent=4,
        )

    return config_path