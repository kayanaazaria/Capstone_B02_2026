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
# MODEL SELECTION (see models/ and MODELS.md)
# ============================================================

# Default architecture used when no --model flag is given.
MODEL_NAME = "1dcnn_gru"

_CNN_FRONTEND = {
    "in_channels": 56,
    "conv_channels": [64, 128],
    "kernel_sizes": [5, 3],
    "pooling": [2, 2],
}

# Per-architecture hyperparameters. "1dcnn_gru" is MODEL_CONFIG itself.
MODEL_CONFIGS = {
    "1dcnn_gru": MODEL_CONFIG,
    "1dcnn_bigru": {
        "type": "CNN1D_BiGRU",
        **_CNN_FRONTEND,
        "rnn_hidden_size": 32,
        "rnn_num_layers": 1,
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "1dcnn_lstm": {
        "type": "CNN1D_LSTM",
        **_CNN_FRONTEND,
        "rnn_hidden_size": 64,
        "rnn_num_layers": 1,
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "1dcnn_bilstm": {
        "type": "CNN1D_BiLSTM",
        **_CNN_FRONTEND,
        "rnn_hidden_size": 32,
        "rnn_num_layers": 1,
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "bilstm_attention": {
        "type": "BiLSTM_Attention",
        "in_channels": 56,
        "rnn_hidden_size": 32,
        "rnn_num_layers": 1,
        "attention_hidden_size": 32,
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "1dcnn_bigru_attention": {
        "type": "CNN1D_BiGRU_Attention",
        **_CNN_FRONTEND,
        "rnn_hidden_size": 32,
        "rnn_num_layers": 1,
        "attention_hidden_size": 32,
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "tcn": {
        "type": "TCN",
        "in_channels": 56,
        "tcn_channels": 48,
        "kernel_size": 3,
        "dilations": [1, 2, 4, 8, 16],
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "resnet1d": {
        "type": "ResNet1D",
        "in_channels": 56,
        "stem_channels": 32,
        "stem_kernel_size": 7,
        "stage_channels": [32, 48, 64],
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "transformer": {
        "type": "Transformer",
        "in_channels": 56,
        "d_model": 64,
        "nhead": 4,
        "num_layers": 2,
        "dim_feedforward": 128,
        "max_len": 150,
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
    "cnn_only": {
        "type": "CNN1D_Only",
        **_CNN_FRONTEND,
        "fc_hidden_size": 32,
        "dropout_rate": 0.3,
    },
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


def resolve_model_name(model_name=None):
    """Return a valid model name (None -> MODEL_NAME)."""
    name = MODEL_NAME if model_name is None else model_name

    if name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available models: {', '.join(MODEL_CONFIGS)}"
        )

    return name


def _read_experiment_config(experiment_dir):
    config_path = Path(experiment_dir) / "config.json"

    if not config_path.exists():
        return {}

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def get_experiment_model_name(experiment_dir):
    """Model name recorded in config.json (legacy dirs -> '1dcnn_gru')."""
    return _read_experiment_config(experiment_dir).get(
        "model_name"
    ) or "1dcnn_gru"


def create_experiment_dir(model_name=None, parent_dir=None):
    """Create a new unique experiment directory.

    Name: {EXPERIMENT_PREFIX}_{model_name}_{timestamp}
    """
    name = resolve_model_name(model_name)
    root = Path(parent_dir) if parent_dir is not None else EXPERIMENTS_DIR

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{EXPERIMENT_PREFIX}_{name}_{timestamp}"

    experiment_dir = root / base_name

    counter = 1
    while experiment_dir.exists():
        experiment_dir = root / f"{base_name}_{counter:02d}"
        counter += 1

    experiment_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return experiment_dir


def find_latest_experiment(model_name=None):
    """Find the latest v1 baseline experiment (optionally of one model)."""
    if not EXPERIMENTS_DIR.exists():
        raise FileNotFoundError(
            "No experiments directory found. Run train_v1.py "
            "or run_experiment.py first."
        )

    experiments = [
        p
        for p in EXPERIMENTS_DIR.iterdir()
        if p.is_dir()
        and p.name.startswith(f"{EXPERIMENT_PREFIX}_")
    ]

    if model_name is not None:
        experiments = [
            p
            for p in experiments
            if get_experiment_model_name(p) == model_name
        ]

    experiments = sorted(
        experiments,
        key=lambda p: (
            _read_experiment_config(p).get("created_at") or "",
            p.name,
        ),
    )

    if not experiments:
        if model_name is not None:
            raise FileNotFoundError(
                f"No v1 baseline experiment found for model '{model_name}'."
            )
        raise FileNotFoundError(
            "No v1 baseline experiment found."
        )

    return experiments[-1]


def create_base_config(experiment_dir, model_name=None):
    """Create the configuration snapshot for one experiment."""
    name = resolve_model_name(model_name)

    config = {
        "experiment_name": experiment_dir.name,
        "model_name": name,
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

        "model": deepcopy(MODEL_CONFIGS[name]),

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