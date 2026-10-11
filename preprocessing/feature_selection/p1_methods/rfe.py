"""
rfe.py — Recursive Feature Elimination, selection family, supervised.

Same collapse-to-fit, slice-raw-to-transform pattern as mutual_information.py,
but ranks subcarriers by repeatedly fitting a classifier and dropping the
least useful one -- captures interactions between subcarriers that MI's
univariate scoring misses, at higher fit cost.
"""
import numpy as np
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from ..base import FeatureSelector
from ..config import K


class RFESelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.selected_idx = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        energy_per_sc = np.sum(X ** 2, axis=1)  # [N, 56], same collapse as MI
        # Scaling is fitted only on the training fold passed to this selector.
        # It stabilizes the internal RFE estimator without changing the raw
        # channels returned by transform().
        ranked_features = StandardScaler().fit_transform(energy_per_sc)
        estimator = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        )
        rfe = RFE(estimator, n_features_to_select=self.k)
        rfe.fit(ranked_features, y)
        self.selected_idx = np.where(rfe.support_)[0]

    def transform(self, window: np.ndarray) -> np.ndarray:
        return window[:, self.selected_idx]
