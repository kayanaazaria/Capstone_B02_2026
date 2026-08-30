"""
base.py — Feature selector interface only.

Every candidate (P1's 3 methods, P2's 3 methods) implements this same
fit/transform shape, so run_comparison.py can score all 6 identically.
See docs/interfaces.md #4 for the full contract. Concrete methods live in
p1_methods/ and p2_methods/, not here.
"""
import numpy as np


class FeatureSelector:
    """Interface every method implements. Subclass this or just match the shape."""
    k: int

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """X: [N,150,56] TRAINING windows only. y: [N] labels.
        Unsupervised methods may ignore y."""
        raise NotImplementedError

    def transform(self, window: np.ndarray) -> np.ndarray:
        """window: [150,56] -> [150,k]. Called on train AND test windows,
        after fit()."""
        raise NotImplementedError