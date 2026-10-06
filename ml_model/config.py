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
    / "now_opi_2win_025_200"
    / "manual_labels"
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
    "in_channels": 12,  # Reduced from 56 by Feature Selection
    "use_feature_selection": "manual_variance",  # Using the tournament winner!
    "k_features": 12,

    "conv_channels": [64, 128],
    "kernel_sizes": [5, 3],
    "pooling": [2, 2],

    "gru_hidden_size": 128,
    "gru_num_layers": 2,
    "bidirectional": True,

    "fc_hidden_size": 64,
    "dropout_rate": 0.4,
}


# ============================================================
# TRAINING
# ============================================================

TRAINING_CONFIG = {
    "batch_size": 64,
    "epochs": 50,
    "optimizer": "AdamW",
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "loss": "BCEWithLogitsLoss",
    "scheduler": "CosineAnnealingLR",

    "augmentation": False,
    "classification_threshold": 0.5,
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 456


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
    "butterworth_cutoff_hz": 20.0,
    "window_sec": 2.0,
    "stride_sec": 0.25,
    "target_samples": 200,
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
            "input_shape": [200, MODEL_CONFIG["in_channels"]],
            "num_channels": MODEL_CONFIG["in_channels"],
            "num_timesteps": 200,
            "binary_classification": True,
            "label_rule": "manual fall interval: overlap >= 0.5s -> 1; zero overlap -> 0; partial -> excluded",
        },

        "preprocessing": deepcopy(PREPROCESSING_CONFIG),

        "representation": deepcopy(REPRESENTATION_CONFIG),

        "normalization": deepcopy(NORMALIZATION_CONFIG),

        "model": deepcopy(MODEL_CONFIG),

        "training": {
            **deepcopy(TRAINING_CONFIG),
            "random_seed": RANDOM_SEED,
            "pos_weight": None,
        },

        "split": {
            **deepcopy(SPLIT_CONFIG),
            "random_state": RANDOM_SEED,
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