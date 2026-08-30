"""
manual_variance.py — Selection family, unsupervised heuristic baseline.

Keeps the top-k raw subcarriers with the highest variance across all
training windows -- the simplest possible "pick the subcarriers that
actually move" heuristic, using no label information at all. This is the
baseline every "smarter" supervised method (MI, RFE, RF) should be able to
beat -- if one of them can't, that's a real finding, not a failure.
"""
import numpy as np
from ..base import FeatureSelector
from ..config import K


class ManualVarianceSelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.selected_idx = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        variance_per_sc = X.var(axis=(0, 1))  # [56] -- across all windows and time
        self.selected_idx = np.argsort(variance_per_sc)[::-1][:self.k]

    def transform(self, window: np.ndarray) -> np.ndarray:
        return window[:, self.selected_idx]
