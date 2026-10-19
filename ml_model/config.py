from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / ".."
    / "preprocessing"
    / "processed"
    / "opi_15win_cutoff10"
    / "manual_labels"
    / "filtered_windows.npz"
)

EXPERIMENTS_DIR = BASE_DIR / "experiments"

# Separate output path for the augmentation training track (train_aug.py).
# Keeps augmented runs out of the shared experiments/ folder.
EXPERIMENTS_ML_DIR = BASE_DIR / "experiments_ml"


# ============================================================
# EXPERIMENT
# ============================================================

EXPERIMENT_PREFIX = "multi_opi_15win_025_150_cutoff10_overlap05_exp"

# Prefix for the augmentation training track (train_aug.py).
EXPERIMENT_ML_PREFIX = "ml_15win_025_150_cutoff10_overlap05_aug_exp"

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

    "classification_threshold": 0.5,
}


# ============================================================
# TRAINING (independent _ml track)
# ============================================================
# Used only by train_aug.py. Identical to TRAINING_CONFIG above except training
# augmentation is enabled. Kept as a separate dict so the baseline track above

TRAINING_CONFIG_ML = {
    "batch_size": 64,
    "epochs": 30,
    "optimizer": "AdamW",
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "loss": "BCEWithLogitsLoss",
    "scheduler": "CosineAnnealingLR",

    "augmentation": {
        "enabled": True,

        # Additive Gaussian noise on every sample. Simulates measurement noise.
        "jitter": {
            "prob": 0.5,
            "std": 0.08,
        },

        # Multiply the whole window by one random factor ~ N(1, sigma).
        # Simulates global amplitude variation (distance / gain changes).
        "scaling": {
            "prob": 0.5,
            "sigma": 0.10,
        },

        # Smooth multiplicative warp along time, per channel, built from a few
        # random knots ~ N(1, sigma) interpolated to all 150 timesteps.
        # Simulates slow, non-uniform amplitude drift within a window.
        "magnitude_warp": {
            "prob": 0.5,
            "sigma": 0.10,
            "knots": 4,
        },
    },
    "classification_threshold": 0.5,
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

# Controls which trials belong to train / validation / test.
# Keep fixed when comparing preprocessing or model experiments.
SPLIT_SEED = 42

# Controls model initialization, DataLoader shuffling, dropout, etc.
TRAINING_SEED = 42

# Use the same seeds for every configuration being compared. The multi-seed
# runner keeps SPLIT_SEED fixed and trains one fresh model per seed.
MULTI_SEED_TRAINING_SEEDS = [42, 12345, 2026]


# ============================================================
# PREPROCESSING SNAPSHOT
# ============================================================
# These values describe the locked v1 preprocessing.
# The actual preprocessing implementation remains the source
# of truth. These values are recorded in config.json so each
# ML experiment documents which preprocessing version it used.

PREPROCESSING_CONFIG = {
    "version": "v1",
    "target_fs_hz": 100,
    "dc_ema_tau_sec": 3.0,
    "butterworth_order": 4,
    "butterworth_cutoff_hz": 10.0,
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


def create_experiment_dir_ml():
    EXPERIMENTS_ML_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{EXPERIMENT_ML_PREFIX}_{timestamp}"

    experiment_dir = EXPERIMENTS_ML_DIR / base_name

    counter = 1
    while experiment_dir.exists():
        experiment_dir = EXPERIMENTS_ML_DIR / f"{base_name}_{counter:02d}"
        counter += 1

    experiment_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return experiment_dir


def find_latest_experiment_ml():
    """Find the latest experiment produced by the _ml track."""
    if not EXPERIMENTS_ML_DIR.exists():
        raise FileNotFoundError(
            "No experiments_ml directory found. Run train_aug.py first."
        )

    experiments = sorted(
        [
            p
            for p in EXPERIMENTS_ML_DIR.iterdir()
            if p.is_dir()
            and p.name.startswith(f"{EXPERIMENT_ML_PREFIX}_")
        ],
        key=lambda p: p.name,
    )

    if not experiments:
        raise FileNotFoundError(
            "No _ml experiment found."
        )

    return experiments[-1]


def create_base_config_ml(experiment_dir):
    """Create the configuration snapshot for one _ml experiment.

    Identical to create_base_config but records TRAINING_CONFIG_ML (which has
    training augmentation enabled) under the "training" key.
    """
    config = create_base_config(experiment_dir)
    config["training"] = {
        **deepcopy(TRAINING_CONFIG_ML),
        "random_seed": TRAINING_SEED,
        "pos_weight": None,
    }
    return config


def create_base_config(experiment_dir):
    """Create the configuration snapshot for one experiment."""
    config = {
        "experiment_name": experiment_dir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),

        "data": {
            "source": str(DATA_PATH),
            "input_shape": [
                PREPROCESSING_CONFIG["target_samples"],
                MODEL_CONFIG["in_channels"],
            ],
            "num_channels": MODEL_CONFIG["in_channels"],
            "num_timesteps": PREPROCESSING_CONFIG["target_samples"],
            "binary_classification": True,
            "label_rule": (
                "manual fall interval: overlap >= 0.5s -> 1; zero overlap -> "
                "0; partial overlap below 0.5s -> ambiguous/excluded"
            ),
        },

        "preprocessing": deepcopy(PREPROCESSING_CONFIG),

        "representation": deepcopy(REPRESENTATION_CONFIG),

        "normalization": deepcopy(NORMALIZATION_CONFIG),

        "model": deepcopy(MODEL_CONFIG),

        "training": {
            **deepcopy(TRAINING_CONFIG),
            "random_seed": TRAINING_SEED,
            "pos_weight": None,
        },

        "split": {
            **deepcopy(SPLIT_CONFIG),
            "random_state": SPLIT_SEED,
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
