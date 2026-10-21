"""Pure NumPy inference for a deployed Random Forest fall classifier.

The counterpart to ``model.NumpyFallModel`` (CNN-GRU) and
``svm_model.NumpySVMFallModel`` (SVM). It exposes the identical public surface
so all three are interchangeable behind ``load_model``:

    model = NumpyRFFallModel(artifact_dir)
    prob = model.probability(window)   # window is unscaled (150, 56)

Only inference lives here. Fitting the RandomForest and its feature
StandardScaler happens on the training machine in ``train_export_rf.py`` with
scikit-learn; this file re-implements the forest forward pass with NumPy alone
so the Orange Pi needs neither scikit-learn nor scipy.

A RandomForest probability is the mean, over all trees, of the positive-class
leaf fraction each tree lands in. Every sklearn tree is exported as four flat
arrays (children_left, children_right, feature, threshold) plus a per-node
positive-probability array; traversal is a deterministic comparison walk, so
the NumPy forward pass reproduces sklearn's predict_proba exactly.

Artifact layout (same discipline as the CNN-GRU / SVM export):
  weights.npz  - scaler_mean, scaler_scale, and for each tree the flattened
                 children_left/right, feature, threshold, value_pos arrays
                 concatenated with a per-tree node-count index.
  manifest.json- records model_type="random_forest", n_trees, hashes, feature
                 count, input_shape [150, 56], and the threshold.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .features import FEATURE_COUNT, extract_features


class NumpyRFFallModel:
    """One-window Random Forest inference; accepts unscaled CSI (150, 56)."""

    def __init__(self, artifact_dir: str | Path):
        directory = Path(artifact_dir)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("model_type") != "random_forest":
            raise ValueError(
                f"{directory}: manifest model_type is "
                f"{self.manifest.get('model_type')!r}, expected 'random_forest'"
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

        feature_count = int(self.manifest["feature_count"])
        if feature_count != FEATURE_COUNT:
            raise ValueError(
                f"Artifact feature_count {feature_count} != current feature "
                f"definition {FEATURE_COUNT}. Re-export the RF after changing "
                "live_continuous/features.py."
            )

        self.scaler_mean = arrays["scaler_mean"].astype(np.float64)
        self.scaler_scale = arrays["scaler_scale"].astype(np.float64)
        if self.scaler_mean.shape != (FEATURE_COUNT,) or self.scaler_scale.shape != (FEATURE_COUNT,):
            raise ValueError("Scaler shape does not match the feature count")
        if np.any(self.scaler_scale <= 0):
            raise ValueError("Invalid scaler scale")

        # Forest stored as flat concatenated arrays + per-tree offsets.
        self.n_trees = int(self.manifest["n_trees"])
        self._offsets = arrays["tree_offsets"].astype(np.int64)  # (n_trees+1,)
        self._children_left = arrays["children_left"].astype(np.int64)
        self._children_right = arrays["children_right"].astype(np.int64)
        self._feature = arrays["feature"].astype(np.int64)
        self._threshold = arrays["threshold"].astype(np.float64)
        self._value_pos = arrays["value_pos"].astype(np.float64)  # P(fall) at each node
        if len(self._offsets) != self.n_trees + 1:
            raise ValueError("tree_offsets length must be n_trees + 1")

    def _scaled_features(self, unscaled_window: np.ndarray) -> np.ndarray:
        if unscaled_window.shape != self.input_shape:
            raise ValueError(f"Expected window {self.input_shape}; got {unscaled_window.shape}")
        raw = extract_features(unscaled_window)
        return (raw - self.scaler_mean) / self.scaler_scale

    def _tree_prob(self, tree_index: int, x: np.ndarray) -> float:
        """Walk one tree to its leaf and return that leaf's P(fall).

        sklearn's tree compares the feature value in float32 (its internal
        DTYPE), so near-threshold values can branch differently from a float64
        comparison. We cast the feature the same way to reproduce sklearn's
        branch choice bit-for-bit.
        """
        base = int(self._offsets[tree_index])
        node = 0
        while True:
            gidx = base + node
            left = int(self._children_left[gidx])
            if left == -1:  # leaf (sklearn uses -1 for both children at a leaf)
                return float(self._value_pos[gidx])
            feat = int(self._feature[gidx])
            thr = float(self._threshold[gidx])
            # sklearn compares the feature in float32; cast to match so
            # near-threshold branches agree bit-for-bit.
            xv = float(np.float32(x[feat]))
            # sklearn decision rule: go left when x[feature] <= threshold.
            # children_left/right store tree-local node indices (0-based within
            # each tree), so assign them directly -- do NOT subtract base.
            node = left if xv <= thr else int(self._children_right[gidx])

    def probability(self, unscaled_window: np.ndarray) -> float:
        """Calibrated P(fall) in [0, 1] = mean positive leaf fraction over trees."""
        x = self._scaled_features(unscaled_window)
        total = 0.0
        for t in range(self.n_trees):
            total += self._tree_prob(t, x)
        return float(total / self.n_trees)
