"""Pure NumPy inference for the selected 56-channel 1D-CNN (no GRU).

Counterpart to model.NumpyFallModel (CNN-GRU). Same two conv blocks, but the
temporal sequence is global-average-pooled over time and sent straight to the
32-unit head -- no recurrence. Exposes the identical surface so it is
interchangeable behind load_model:

    model = NumpyCNNFallModel(artifact_dir)
    prob = model.probability(window)   # window is unscaled (150, 56)

Exporting the PyTorch checkpoint happens on the training machine in
export_cnn.py; this file re-implements the forward pass with NumPy alone.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, padding: int) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (padding, padding)))
    length = padded.shape[1] - weight.shape[2] + 1
    result = np.broadcast_to(bias[:, None], (weight.shape[0], length)).copy()
    for position in range(weight.shape[2]):
        result += weight[:, :, position] @ padded[:, position:position + length]
    return result


def _batchnorm(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    mean = weights[f"{prefix}.running_mean"][:, None]
    var = weights[f"{prefix}.running_var"][:, None]
    gamma = weights[f"{prefix}.weight"][:, None]
    beta = weights[f"{prefix}.bias"][:, None]
    return (x - mean) / np.sqrt(var + 1e-5) * gamma + beta


def _pool2(x: np.ndarray) -> np.ndarray:
    return x[:, : (x.shape[1] // 2) * 2].reshape(x.shape[0], -1, 2).max(axis=2)


class NumpyCNNFallModel:
    """One-window 1D-CNN (no GRU) inference; accepts unscaled CSI (150, 56)."""

    def __init__(self, artifact_dir: str | Path):
        directory = Path(artifact_dir)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("model_type") != "cnn_1d":
            raise ValueError(
                f"{directory}: manifest model_type is "
                f"{self.manifest.get('model_type')!r}, expected 'cnn_1d'"
            )
        weights_path = directory / self.manifest["weights_file"]
        digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if digest != self.manifest["weights_sha256"]:
            raise ValueError(f"Weight checksum mismatch: {weights_path}")
        with np.load(weights_path, allow_pickle=False) as saved:
            self.weights = {name: saved[name].astype(np.float32) for name in saved.files}
        self.mean = self.weights.pop("scaler_mean")
        self.scale = self.weights.pop("scaler_scale")
        self.input_shape = tuple(self.manifest["input_shape"])
        if self.input_shape != (150, 56) or self.mean.shape != (56,) or self.scale.shape != (56,):
            raise ValueError("Deployment artifact does not match the 150 x 56 baseline")
        if np.any(self.scale <= 0):
            raise ValueError("Invalid scaler scale")
        w = self.weights
        required_shapes = {
            "conv_block.0.weight": (64, 56, 5),
            "conv_block.5.weight": (128, 64, 3),
            "fc.0.weight": (32, 128),
            "fc.3.weight": (1, 32),
        }
        for name, shape in required_shapes.items():
            if name not in w or w[name].shape != shape:
                raise ValueError(f"Unexpected {name} shape in {weights_path}")
        if any("gru" in key for key in w):
            raise ValueError("Artifact contains GRU weights; expected a pure CNN")

    def logit(self, unscaled_window: np.ndarray) -> float:
        if unscaled_window.shape != self.input_shape:
            raise ValueError(f"Expected window {self.input_shape}; got {unscaled_window.shape}")
        x = (np.asarray(unscaled_window, dtype=np.float32) - self.mean) / self.scale
        w = self.weights
        x = _conv1d(x.T, w["conv_block.0.weight"], w["conv_block.0.bias"], 2)
        x = np.maximum(_batchnorm(x, w, "conv_block.1"), 0)
        x = _pool2(x)
        x = _conv1d(x, w["conv_block.5.weight"], w["conv_block.5.bias"], 1)
        x = np.maximum(_batchnorm(x, w, "conv_block.6"), 0)
        x = _pool2(x)                      # (128, T')
        pooled = x.mean(axis=1)            # global average pool over time -> (128,)
        hidden = np.maximum(w["fc.0.weight"] @ pooled + w["fc.0.bias"], 0)
        return float((w["fc.3.weight"] @ hidden + w["fc.3.bias"])[0])

    def probability(self, unscaled_window: np.ndarray) -> float:
        logit = self.logit(unscaled_window)
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -80, 80))))
