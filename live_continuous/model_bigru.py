"""Pure NumPy inference for the 56-channel 1D-CNN + BiGRU.

Counterpart to model.NumpyFallModel (unidirectional CNN-GRU). Same two conv
blocks, but the GRU runs in both directions; the head takes the concatenated
final forward state and final backward state (2 * hidden). Exposes the identical
surface so it is interchangeable behind load_model.

Exporting the PyTorch checkpoint happens on the training machine in
export_bigru.py; this file re-implements the forward pass with NumPy alone.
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -80, 80)
    return 1.0 / (1.0 + np.exp(-x))


def _gru_scan(seq: np.ndarray, wi, wh, bi, bh) -> np.ndarray:
    """Run a single-direction GRU over seq (T, input); return final hidden."""
    h = np.zeros(wh.shape[1], dtype=np.float32)
    for t in range(seq.shape[0]):
        gi = wi @ seq[t] + bi
        gh = wh @ h + bh
        ri, zi, ni = np.split(gi, 3)
        rh, zh, nh = np.split(gh, 3)
        reset = _sigmoid(ri + rh)
        update = _sigmoid(zi + zh)
        candidate = np.tanh(ni + reset * nh)
        h = (1.0 - update) * candidate + update * h
    return h


class NumpyBiGRUFallModel:
    """One-window CNN+BiGRU inference; accepts unscaled CSI (150, 56)."""

    def __init__(self, artifact_dir: str | Path):
        directory = Path(artifact_dir)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("model_type") != "cnn_bigru":
            raise ValueError(
                f"{directory}: manifest model_type is "
                f"{self.manifest.get('model_type')!r}, expected 'cnn_bigru'"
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
            "gru.weight_ih_l0": (192, 128),
            "gru.weight_hh_l0": (192, 64),
            "gru.weight_ih_l0_reverse": (192, 128),
            "gru.weight_hh_l0_reverse": (192, 64),
            "fc.0.weight": (32, 128),  # 2*hidden = 128 input to the head
            "fc.3.weight": (1, 32),
        }
        for name, shape in required_shapes.items():
            if name not in w or w[name].shape != shape:
                raise ValueError(f"Unexpected {name} shape in {weights_path}")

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
        seq = _pool2(x).T                     # (T', 128)

        # Forward GRU final state = after processing seq in order.
        fwd = _gru_scan(seq, w["gru.weight_ih_l0"], w["gru.weight_hh_l0"],
                        w["gru.bias_ih_l0"], w["gru.bias_hh_l0"])
        # Backward GRU final state = after processing seq reversed.
        bwd = _gru_scan(seq[::-1], w["gru.weight_ih_l0_reverse"], w["gru.weight_hh_l0_reverse"],
                        w["gru.bias_ih_l0_reverse"], w["gru.bias_hh_l0_reverse"])

        combined = np.concatenate([fwd, bwd])  # (128,)
        hidden = np.maximum(w["fc.0.weight"] @ combined + w["fc.0.bias"], 0)
        return float((w["fc.3.weight"] @ hidden + w["fc.3.bias"])[0])

    def probability(self, unscaled_window: np.ndarray) -> float:
        logit = self.logit(unscaled_window)
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -80, 80))))
