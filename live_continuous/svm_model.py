"""Pure NumPy inference for a deployed SVM fall classifier.

The counterpart to ``model.NumpyFallModel`` (CNN-GRU). It exposes the identical
public surface so the two are interchangeable behind ``load_model``:

    model = NumpySVMFallModel(artifact_dir)
    prob = model.probability(window)   # window is unscaled (150, 56)

Only inference lives here. Fitting the SVM, its StandardScaler and the Platt
probability calibration happens on the training machine in
``train_export_svm.py`` with scikit-learn; this file re-implements the forward
pass with NumPy alone so the Orange Pi needs neither scikit-learn nor scipy.

Artifact layout (same discipline as the CNN-GRU export):
  weights.npz  - scaler_mean, scaler_scale, feature-space arrays, Platt A/B,
                 and for an RBF kernel the support vectors and dual coeffs.
  manifest.json- records model_type="svm", kernel, hashes, feature count,
                 input_shape [150, 56], and the threshold.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .features import FEATURE_COUNT, extract_features


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(x, -80, 80)
    return 1.0 / (1.0 + np.exp(-x))


class NumpySVMFallModel:
    """One-window SVM inference; accepts unscaled CSI with shape (150, 56)."""

    def __init__(self, artifact_dir: str | Path):
        directory = Path(artifact_dir)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("model_type") != "svm":
            raise ValueError(
                f"{directory}: manifest model_type is "
                f"{self.manifest.get('model_type')!r}, expected 'svm'"
            )
        weights_path = directory / self.manifest["weights_file"]
        digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if digest != self.manifest["weights_sha256"]:
            raise ValueError(f"Weight checksum mismatch: {weights_path}")

        with np.load(weights_path, allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}

        self.input_shape = tuple(self.manifest["input_shape"])
        if self.input_shape != (150, 56):
            raise ValueError("Deployment artifact does not match the 150 x 56 baseline")

        self.kernel = self.manifest["kernel"]
        if self.kernel not in ("linear", "rbf"):
            raise ValueError(f"Unsupported SVM kernel: {self.kernel}")

        feature_count = int(self.manifest["feature_count"])
        if feature_count != FEATURE_COUNT:
            raise ValueError(
                f"Artifact feature_count {feature_count} != current feature "
                f"definition {FEATURE_COUNT}. Re-export the SVM after changing "
                "live_continuous/features.py."
            )

        self.scaler_mean = arrays["scaler_mean"].astype(np.float64)
        self.scaler_scale = arrays["scaler_scale"].astype(np.float64)
        if self.scaler_mean.shape != (FEATURE_COUNT,) or self.scaler_scale.shape != (FEATURE_COUNT,):
            raise ValueError("Scaler shape does not match the feature count")
        if np.any(self.scaler_scale <= 0):
            raise ValueError("Invalid scaler scale")

        # Platt scaling turns the signed decision value into a probability:
        #   P(fall) = sigmoid(A * decision + B)
        self.platt_a = float(arrays["platt_a"])
        self.platt_b = float(arrays["platt_b"])

        if self.kernel == "linear":
            # decision(x) = w . x + b  (x already in scaled feature space)
            self.coef = arrays["coef"].astype(np.float64).reshape(-1)
            self.intercept = float(arrays["intercept"])
            if self.coef.shape != (FEATURE_COUNT,):
                raise ValueError("Linear SVM coef shape mismatch")
        else:
            # decision(x) = sum_i dual_coef_i * exp(-gamma * ||x - sv_i||^2) + b
            self.support_vectors = arrays["support_vectors"].astype(np.float64)
            self.dual_coef = arrays["dual_coef"].astype(np.float64).reshape(-1)
            self.intercept = float(arrays["intercept"])
            self.gamma = float(self.manifest["gamma"])
            if self.support_vectors.ndim != 2 or self.support_vectors.shape[1] != FEATURE_COUNT:
                raise ValueError("RBF support vector shape mismatch")
            if self.dual_coef.shape[0] != self.support_vectors.shape[0]:
                raise ValueError("dual_coef length must match number of support vectors")
            # Precompute squared norms of support vectors for the kernel.
            self._sv_sq = np.square(self.support_vectors).sum(axis=1)

    def _scaled_features(self, unscaled_window: np.ndarray) -> np.ndarray:
        if unscaled_window.shape != self.input_shape:
            raise ValueError(f"Expected window {self.input_shape}; got {unscaled_window.shape}")
        raw = extract_features(unscaled_window)
        return (raw - self.scaler_mean) / self.scaler_scale

    def decision(self, unscaled_window: np.ndarray) -> float:
        """Signed SVM decision value (not a probability)."""
        x = self._scaled_features(unscaled_window)
        if self.kernel == "linear":
            return float(self.coef @ x + self.intercept)
        # RBF: ||x - sv||^2 = ||x||^2 - 2 x.sv + ||sv||^2
        x_sq = float(x @ x)
        cross = self.support_vectors @ x
        sq_dist = x_sq - 2.0 * cross + self._sv_sq
        kernel = np.exp(-self.gamma * sq_dist)
        return float(self.dual_coef @ kernel + self.intercept)

    def probability(self, unscaled_window: np.ndarray) -> float:
        """Calibrated P(fall) in [0, 1], matching NumpyFallModel.probability."""
        decision = self.decision(unscaled_window)
        return float(_sigmoid(self.platt_a * decision + self.platt_b))
