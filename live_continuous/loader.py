"""Model backend selection for the live/replay runners.

Both ``NumpyFallModel`` (CNN-GRU) and ``NumpySVMFallModel`` (SVM) expose the
same surface: construct from an artifact directory, then call
``probability(window)`` on an unscaled (150, 56) window. ``load_model`` reads
the artifact's ``manifest.json`` and returns the matching backend, so switching
models is just pointing at a different artifact directory. The runners never
need to know which family they loaded.

Backend is chosen by the manifest's ``model_type`` field:
  - "cnn_gru" (or missing, for the original CNN-GRU artifacts) -> NumpyFallModel
  - "svm"                                                       -> NumpySVMFallModel
  - "random_forest"                                            -> NumpyRFFallModel
  - "cnn_1d"                                                   -> NumpyCNNFallModel
  - "cnn_bigru"                                                -> NumpyBiGRUFallModel
"""

from __future__ import annotations

import json
from pathlib import Path

from .model import NumpyFallModel
from .svm_model import NumpySVMFallModel
from .rf_model import NumpyRFFallModel
from .model_cnn import NumpyCNNFallModel
from .model_bigru import NumpyBiGRUFallModel

# Single config file that selects the active model without touching code.
# Edit active_model.json's "model_dir" to switch between CNN-GRU and SVM.
ACTIVE_MODEL_CONFIG = Path(__file__).resolve().parent / "active_model.json"
FALLBACK_MODEL_DIR = "live_continuous/artifacts/cutoff10/seed_2026"


def active_model_dir() -> str:
    """Return the model dir chosen in active_model.json.

    Falls back to the CNN-GRU seed 2026 baseline when the config is missing or
    does not name a model_dir, so existing behaviour is unchanged if nobody
    created the config.
    """
    if ACTIVE_MODEL_CONFIG.exists():
        try:
            config = json.loads(ACTIVE_MODEL_CONFIG.read_text(encoding="utf-8"))
            model_dir = config.get("model_dir")
            if model_dir:
                return str(model_dir)
        except (json.JSONDecodeError, OSError):
            pass
    return FALLBACK_MODEL_DIR


def active_compare_model_dir() -> str | None:
    """Return the optional comparison model dir from active_model.json, or None."""
    if ACTIVE_MODEL_CONFIG.exists():
        try:
            config = json.loads(ACTIVE_MODEL_CONFIG.read_text(encoding="utf-8"))
            value = config.get("compare_model_dir")
            return str(value) if value else None
        except (json.JSONDecodeError, OSError):
            pass
    return None


def read_model_type(artifact_dir: str | Path) -> str:
    """Return the manifest model_type, defaulting to 'cnn_gru' when absent.

    The original CNN-GRU manifests predate the model_type field, so a manifest
    without it is treated as the CNN-GRU baseline for backward compatibility.
    """
    directory = Path(artifact_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest.json in artifact dir: {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return str(manifest.get("model_type", "cnn_gru"))


def load_model(artifact_dir: str | Path):
    """Load the correct backend for the artifact at ``artifact_dir``.

    Returns an object with a ``probability(window) -> float`` method and a
    ``manifest`` attribute, usable interchangeably by the runners.
    """
    model_type = read_model_type(artifact_dir)
    if model_type == "cnn_gru":
        return NumpyFallModel(artifact_dir)
    if model_type == "svm":
        return NumpySVMFallModel(artifact_dir)
    if model_type == "random_forest":
        return NumpyRFFallModel(artifact_dir)
    if model_type == "cnn_1d":
        return NumpyCNNFallModel(artifact_dir)
    if model_type == "cnn_bigru":
        return NumpyBiGRUFallModel(artifact_dir)
    raise ValueError(
        f"Unknown model_type {model_type!r} in {artifact_dir}. "
        "Expected 'cnn_gru', 'svm', 'random_forest', 'cnn_1d', or 'cnn_bigru'."
    )
